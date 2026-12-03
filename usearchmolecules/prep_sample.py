"""Cross-Subset Sampling - Build the `example` corpus by drawing from the published subsets.

The `example` subset is not converted from a raw source. It is drawn from PubChem, GDB13 and
Enamine REAL so that a single small download shows the whole collection's diversity rather than
one neighbourhood of one subset.

Half of each subset's budget is chosen for spread in 3D shape space, using the `usrcat` vectors
already stored in the conformer shards, and half for structural rarity, so the corpus is both a
credible similarity-search demo and a regression corpus that exercises the uncommon code paths.

Input:
    - data/{source}/parquet/*.3D.parquet - Conformer shards, for `smiles` and `usrcat`

Output:
    - data/example/parquet/*.parquet - Shards with 'smiles' column, 1M rows each
    - data/example/base/*.parquet - Staging copies the 3D generator reads

Usage:

    uv run python -m usearchmolecules.prep_sample
    uv run python -m usearchmolecules.prep_sample --count 1000000
    uv run python -m usearchmolecules.prep_sample --sources pubchem gdb13

Project: USearchMolecules
File: usearchmolecules/prep_sample.py
Author: Ash Vardanian
Date: August 22, 2026
"""

import argparse
import logging
import os
import random
import re
import shutil
from collections import defaultdict
from collections.abc import Iterator, Sequence
from itertools import batched
from pathlib import Path

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from numpy.typing import NDArray

from usearchmolecules.dataset import BATCH_SIZE, SEED, SHARD_SIZE, atomic_output, shard_name

logger = logging.getLogger(__name__)

# Elements MMFF94 can type. Anything else lands in the `off_mmff_element` bucket.
MMFF_ELEMENTS = frozenset(
    ("H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I", "Fe", "Zn", "Na", "K", "Ca", "Mg", "Cu", "Li")
)

# Atom counts either side of the pipeline's dispatch tiers, where kernel sizing changes.
ATOM_BIN_EDGES = frozenset({16, 17, 32, 33, 48, 49, 64, 65, 80, 81, 96, 97, 112, 113, 127, 128, 129})

BRACKET_ATOM = re.compile(r"\[(\d*)([A-Z][a-z]?)")
# Four or more single-halogen branches on one atom, which is how `SF5` and its relatives are
# written. MMFF94 refuses them for their valence rather than their element, so the element scan
# above cannot see them.
HYPERVALENT = re.compile(r"(?:\((?:F|Cl|Br|I)\)){4,}")
RING_CLOSURE = re.compile(r"[%\d]")

# region Candidate Pool


type CandidateBlock = tuple[list[str], NDArray[np.int32], NDArray[np.int32], NDArray[np.float32], str, int]


def _smiles_span(path: Path, start: int, count: int) -> pa.ChunkedArray:
    """Read the 2D rows covering a 3D row group, even when group boundaries differ."""
    with pq.ParquetFile(path) as source:
        if start + count > source.metadata.num_rows:
            raise ValueError(f"Unaligned fingerprint and conformer shards at {path}")
        chunks = []
        dtype = source.schema_arrow.field("smiles").type
        for group in range(source.num_row_groups):
            group_rows = source.metadata.row_group(group).num_rows
            if start >= group_rows:
                start -= group_rows
                continue
            smiles = source.read_row_group(group, columns=["smiles"])["smiles"].slice(start, count)
            chunks.extend(smiles.chunks)
            count -= len(smiles)
            if count == 0:
                break
            start = 0
    return pa.chunked_array(chunks, type=dtype)


def _sample_row_groups(
    paths: list[Path], target_molecules: int, row_group_stride: int, rng: random.Random
) -> list[tuple[Path, int]]:
    """Spread selected row groups across the source shards."""
    with pq.ParquetFile(paths[0]) as probe:
        per_group = probe.metadata.num_rows // max(1, probe.num_row_groups)
        if "conformer_index" in probe.schema_arrow.names:
            per_group //= 3
    groups_needed = max(1, -(-target_molecules // max(1, per_group)))

    plan: list[tuple[Path, int]] = []
    if groups_needed <= len(paths):
        step = len(paths) / groups_needed
        for index in range(groups_needed):
            path = paths[int(index * step)]
            count = pq.read_metadata(path).num_row_groups
            if count:
                plan.append((path, rng.randrange(count)))
        return plan

    per_shard = -(-groups_needed // len(paths))
    for path in paths:
        count = pq.read_metadata(path).num_row_groups
        stop = min(count, per_shard * row_group_stride)
        plan.extend((path, group) for group in range(0, stop, row_group_stride))
    return plan


def iter_candidate_blocks(
    source: str, target_molecules: int, row_group_stride: int, rng: random.Random
) -> Iterator[CandidateBlock]:
    """Yield one batch of shape vectors and SMILES per selected Parquet row group."""
    root = Path("data") / source / "parquet"
    paths = sorted(root.glob("*.3D.parquet"))
    if not paths:
        logger.warning("%s: no conformer shards under %s", source, root)
        return

    plan = _sample_row_groups(paths, target_molecules, row_group_stride, rng)
    logger.info("%s: reading %s row groups across %s shards", source, len(plan), len({p for p, _ in plan}))

    columns = ["n_heavy_atoms", "n_atoms", "usrcat"]
    for path, group in plan:
        with pq.ParquetFile(path) as conformers:
            legacy = "conformer_index" in conformers.schema_arrow.names
            fields = [*columns, "smiles", "conformer_index", "status"] if legacy else columns
            table = conformers.read_row_group(group, columns=fields)
            if not legacy:
                row_start = sum(conformers.metadata.row_group(index).num_rows for index in range(group))

        vectors = table["usrcat"]
        if legacy:
            names = table["smiles"]
            keep = pc.and_(pc.equal(table["conformer_index"], 0), pc.equal(table["status"], 0))
        else:
            path_2d = path.with_name(path.name.removesuffix(".3D.parquet") + ".parquet")
            names = _smiles_span(path_2d, row_start, table.num_rows)
            keep = pc.greater(pc.list_value_length(vectors), 0)

        for column in (vectors, names, table["n_heavy_atoms"], table["n_atoms"]):
            keep = pc.and_(keep, pc.is_valid(column))
        names = names.filter(keep)
        heavy = table["n_heavy_atoms"].filter(keep)
        atoms = table["n_atoms"].filter(keep)
        vectors = vectors.filter(keep)
        if not legacy and len(vectors):
            vectors = pc.list_element(vectors, 0)
            valid = pc.is_valid(vectors)
            names, heavy, atoms, vectors = (pc.filter(column, valid) for column in (names, heavy, atoms, vectors))
        if not len(vectors):
            continue

        values = np.asarray(pc.list_flatten(vectors), dtype=np.float32)
        if values.size != len(vectors) * 60:
            logger.warning("%s: %s group %s has invalid USRCAT vectors", source, path.name, group)
            continue
        yield (
            names.to_pylist(),
            np.asarray(heavy, dtype=np.int32),
            np.asarray(atoms, dtype=np.int32),
            values.reshape(-1, 60),
            str(path),
            group,
        )


# endregion

# region Bucketing


def rarity_buckets(smiles: str, heavy_atoms: int | None, total_atoms: int | None) -> list[str]:
    """Which structural buckets a molecule belongs to, read off the SMILES and the stored counts.

    No RDKit parse: every test here is decidable without a molecule graph, and parsing millions of
    candidates costs hours. A molecule can land in several buckets; the caller charges the emptiest.
    """

    buckets: list[str] = []
    if total_atoms is not None:
        if total_atoms in ATOM_BIN_EDGES:
            buckets.append("atoms_bin_edge")
        if total_atoms > 128:
            buckets.append("atoms_gt_128")
    if heavy_atoms is not None and heavy_atoms <= 16:
        buckets.append("atoms_le_16")
    if "." in smiles:
        buckets.append("multi_fragment")

    isotope = False
    charged = False
    off_mmff = False
    for digits, symbol in BRACKET_ATOM.findall(smiles):
        if digits:
            isotope = True
        if symbol not in MMFF_ELEMENTS:
            off_mmff = True
    if isotope:
        buckets.append("isotope")
    if off_mmff:
        buckets.append("off_mmff_element")
    # A charge is only ever written inside brackets, so the scan stays on bracketed spans.
    for span in re.findall(r"\[[^\]]*\]", smiles):
        if "+" in span or "-" in span:
            charged = True
            break
    if charged:
        buckets.append("formal_charge")
    if HYPERVALENT.search(smiles):
        buckets.append("hypervalent")
    if smiles.count("@") >= 8:
        buckets.append("many_stereo")
    if not RING_CLOSURE.search(smiles):
        buckets.append("acyclic")
    # CXSMILES enhanced-stereo groups ride in a trailing `|...|` block and nothing else carries one.
    if smiles.rstrip().endswith("|"):
        buckets.append("enhanced_stereo")
    if not buckets:
        buckets.append("drug_like")
    return buckets


def shape_bucket_keys(
    vectors: np.ndarray, budget: int, max_components: int, divisions: int, rng: random.Random
) -> np.ndarray:
    """Quantize USRCAT vectors onto a coarse grid over their leading principal components.

    Farthest-point selection is quadratic and out of reach at this scale; a grid spreads the draw in
    one pass. Components are added only while occupied cells stay under the budget, since a grid
    finer than the candidate pool leaves every molecule alone in its own cell.
    """

    sample_size = min(len(vectors), 200_000)
    sample_rows = rng.sample(range(len(vectors)), sample_size)
    sample = vectors[sample_rows].astype(np.float32)
    center = sample.mean(axis=0)
    _, _, basis = np.linalg.svd(sample - center, full_matrices=False)
    basis = basis[:max_components]

    projected = (vectors.astype(np.float32, copy=False) - center) @ basis.T
    target_cells = max(1024, budget // 4)

    keys = np.zeros(len(projected), dtype=np.int64)
    used = 0
    for axis in range(basis.shape[0]):
        # Quantile edges rather than equal widths, so a heavy-tailed component does not put every
        # molecule in one cell.
        edges = np.quantile(projected[sample_rows, axis], np.linspace(0.0, 1.0, divisions + 1)[1:-1])
        candidate = keys * divisions + np.searchsorted(edges, projected[:, axis])
        occupied = len(np.unique(candidate))
        if used and occupied > target_cells:
            break
        keys = candidate
        used = axis + 1
        if occupied > target_cells:
            break
    logger.info(f"  shape grid: {used} of {basis.shape[0]} components, {len(np.unique(keys)):,} occupied cells")
    return keys


# endregion

# region Selection


def draw_round_robin[Key: (int, str)](buckets: dict[Key, list[int]], budget: int, rng: random.Random) -> list[int]:
    """Take from every bucket in turn until the budget is met, so a rare bucket weighs as much as a common one."""

    order = sorted(buckets)
    for key in order:
        rng.shuffle(buckets[key])
    cursors = dict.fromkeys(order, 0)
    taken: list[int] = []
    exhausted = 0
    while len(taken) < budget and exhausted < len(order):
        exhausted = 0
        for key in order:
            if len(taken) >= budget:
                break
            cursor = cursors[key]
            if cursor >= len(buckets[key]):
                exhausted += 1
                continue
            taken.append(buckets[key][cursor])
            cursors[key] = cursor + 1
    return taken


def select_from_source(
    source: str, budget: int, arguments: argparse.Namespace, rng: random.Random
) -> list[tuple[str, str, int]]:
    """Draw `budget` molecules from one subset, half by shape spread and half by structural rarity."""

    smiles: list[str] = []
    heavy_blocks: list[np.ndarray] = []
    atom_blocks: list[np.ndarray] = []
    vector_blocks: list[np.ndarray] = []
    # Which shard and row group each candidate came from, held as one entry per block and an
    # index per candidate, so the conformer rows can be fetched later without a corpus-wide scan.
    origins: list[tuple[str, int]] = []
    origin_blocks: list[np.ndarray] = []
    pool_ceiling = budget * arguments.pool_factor
    for block_smiles, block_heavy, block_atoms, block_vectors, block_path, block_group in iter_candidate_blocks(
        source, pool_ceiling, arguments.row_group_stride, rng
    ):
        room = pool_ceiling - len(smiles)
        if room <= 0:
            break
        take = min(room, len(block_smiles))
        smiles.extend(block_smiles[:take])
        heavy_blocks.append(block_heavy[:take])
        atom_blocks.append(block_atoms[:take])
        vector_blocks.append(block_vectors[:take])
        origin_blocks.append(np.full(take, len(origins), dtype=np.int32))
        origins.append((block_path, block_group))
    if not smiles:
        return []
    heavy = np.concatenate(heavy_blocks)
    atoms = np.concatenate(atom_blocks)
    vectors = np.concatenate(vector_blocks)
    origin_of = np.concatenate(origin_blocks)
    logger.info(f"{source}: pooled {len(smiles):,} candidates for a budget of {budget:,}")

    shape_budget = budget // 2
    rarity_budget = budget - shape_budget

    rarity_pool: dict[str, list[int]] = defaultdict(list)
    for index, entry in enumerate(smiles):
        options = rarity_buckets(entry, int(heavy[index]), int(atoms[index]))
        rarity_pool[min(options, key=lambda name: len(rarity_pool[name]))].append(index)
    logger.info(f"{source}: rarity buckets " + ", ".join(f"{k}={len(v):,}" for k, v in sorted(rarity_pool.items())))
    rarity_taken = draw_round_robin(rarity_pool, rarity_budget, rng)

    # GDB13 carries no salts, isotopes, radicals or charges, so its rarity buckets cannot fill.
    # The shortfall goes back to the shape half rather than to another subset.
    shape_budget += rarity_budget - len(rarity_taken)

    chosen = set(rarity_taken)
    remaining = np.array([index for index in range(len(smiles)) if index not in chosen], dtype=np.int64)
    shape_pool: dict[int, list[int]] = defaultdict(list)
    if len(remaining):
        keys = shape_bucket_keys(vectors[remaining], shape_budget, arguments.components, arguments.divisions, rng)
        for position, key in enumerate(keys):
            shape_pool[int(key)].append(int(remaining[position]))
        logger.info(f"{source}: {len(shape_pool):,} occupied shape cells")
    shape_taken = draw_round_robin(shape_pool, shape_budget, rng)

    picked = rarity_taken + shape_taken
    logger.info(f"{source}: took {len(rarity_taken):,} by rarity and {len(shape_taken):,} by shape")
    return [(smiles[index], *origins[origin_of[index]]) for index in picked]


# endregion

# region Output


def write_shards(rows: list[str], directory: str, shard_size: int) -> int:
    """Write range-named Parquet shards and stage copies for the 3D generator.

    The final range can be shorter than `shard_size`. Return the number of shards written.
    """

    parquet_dir = Path(directory) / "parquet"
    base_dir = Path(directory) / "base"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema([pa.field("smiles", pa.string(), nullable=False)])
    written = 0
    for start in range(0, len(rows), shard_size):
        end = min(start + shard_size, len(rows))
        path = Path(shard_name(directory, start, end, "parquet"))
        with (
            atomic_output(path) as temporary,
            pq.ParquetWriter(temporary, schema, write_statistics=False, use_dictionary=False) as writer,
        ):
            for offset in range(start, end, BATCH_SIZE):
                values = pa.array(rows[offset : min(offset + BATCH_SIZE, end)], type=pa.string())
                writer.write_batch(pa.record_batch([values], schema=schema))
        with atomic_output(base_dir / path.name) as temporary:
            shutil.copyfile(path, temporary)
        written += 1
        logger.info("Wrote %s", path.name)
    return written


# endregion

main_epilog = """
Examples:
  # Build the standard ten-shard example corpus
  uv run python -m usearchmolecules.prep_sample

  # A smaller corpus for a quick check
  uv run python -m usearchmolecules.prep_sample --count 1000000
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Build the example corpus by drawing from the published subsets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=main_epilog,
    )
    parser.add_argument("--dataset", default="example", help="Destination subset (default: example)")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["pubchem", "gdb13", "real"],
        default=["pubchem", "gdb13", "real"],
        help="Subsets to draw from, in equal shares (default: all three)",
    )
    parser.add_argument("--count", type=int, default=10 * SHARD_SIZE, help="Total molecules to draw")
    parser.add_argument("--pool-factor", type=int, default=3, help="Candidates pooled per molecule drawn")
    parser.add_argument(
        "--overdraw",
        type=float,
        default=1.02,
        help="Draw this multiple of the target, so cross-source duplicates cannot leave\n"
        "the corpus a few molecules short of a whole trailing shard",
    )
    parser.add_argument("--row-group-stride", type=int, default=4, help="Take every Nth row group of a shard")
    parser.add_argument(
        "--components",
        type=int,
        default=8,
        help="Most principal components the shape grid may span; it uses fewer if the grid\n"
        "would hold more cells than molecules worth spreading across them",
    )
    parser.add_argument("--divisions", type=int, default=10, help="Quantile divisions per component")
    parser.add_argument("--provenance", help="Write a build-time map of molecule to source shard and row group")
    parser.add_argument(
        "--provenance-only",
        action="store_true",
        help="Write only the provenance map, leaving existing shards untouched",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Selection seed")
    arguments = parser.parse_args(argv)
    for name in ("count", "pool_factor", "row_group_stride", "components", "divisions"):
        if getattr(arguments, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not np.isfinite(arguments.overdraw) or arguments.overdraw < 1:
        parser.error("--overdraw must be finite and at least one")
    if arguments.provenance_only and not arguments.provenance:
        parser.error("--provenance-only requires --provenance")
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    rng = random.Random(arguments.seed)
    directory = os.path.join("data", arguments.dataset)
    per_source, remainder = divmod(int(arguments.count * arguments.overdraw), len(arguments.sources))

    logger.info("Drawing %s molecules into %s from %s", f"{arguments.count:,}", directory, ", ".join(arguments.sources))

    rows: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    for index, source in enumerate(arguments.sources):
        budget = per_source + (index < remainder)
        if not budget:
            continue
        for entry in select_from_source(source, budget, arguments, rng):
            if entry[0] in seen:
                continue
            seen.add(entry[0])
            rows.append(entry)

    rng.shuffle(rows)
    logger.info(f"Selected {len(rows):,} distinct molecules, trimming to {arguments.count:,}")
    rows = rows[: arguments.count]

    if arguments.provenance:
        provenance = Path(arguments.provenance)
        provenance.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([("smiles", pa.string()), ("source_shard", pa.string()), ("source_row_group", pa.int32())])
        with atomic_output(provenance) as temporary, pq.ParquetWriter(temporary, schema) as writer:
            for block in batched(rows, BATCH_SIZE):
                fields = zip(zip(*block, strict=True), schema, strict=True)
                columns = [pa.array(values, type=field.type) for values, field in fields]
                writer.write_batch(pa.record_batch(columns, schema=schema))
        logger.info("Wrote provenance for %s molecules to %s", len(rows), provenance)
        if arguments.provenance_only:
            return 0

    written = write_shards([row[0] for row in rows], directory, SHARD_SIZE)
    logger.info("Wrote %s molecules across %s shards to %s", f"{len(rows):,}", written, directory)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
