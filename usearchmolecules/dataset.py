"""Readers for the sharded Parquet collections and the USearch graphs published beside them.

Small molecules are keyed by an InChIKey UUIDv8 and searched through the ECFP4 and Chamfer graphs,
proteins and antibodies by sequence-derived keys and searched through the protein-alignment graph.

Example usage:
    dataset = FingerprintedDataset.open("data/pubchem")
    results = dataset.search("CC(=O)OC1=CC=CC=C1C(=O)O", count=10)  # Aspirin

Billion-Scale Molecule Search Without Fingerprints or Embeddings
https://www.unum.cloud/blog/search-billion-molecules-without-embeddings

Project: USearchMolecules
File: usearchmolecules/dataset.py
Author: Ash Vardanian
Date: November 18, 2023
"""

from __future__ import annotations

import bisect
import hashlib
import os
import random
from collections import defaultdict
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self, cast, overload

import numpy as np
import numpy.typing as npt
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import stringzilla as sz
from rdkit import Chem
from usearch import Arena, DenseIndex, Executor, HostAccess, Matches, Scalar, SequenceIndex, ShapesIndex

from usearchmolecules.to_fingerprint import MORGAN_BYTES, FingerprintShape, packed_ecfp4

SEED = 42  # For reproducibility
SHARD_SIZE = 1_000_000  # This would result in files between 150 and 300 MB
BATCH_SIZE = 100_000

type GraphPath = str | os.PathLike[str]
type GraphResidency = Literal["ram", "vram", "nvme"]
type SearchMatch = tuple[bytes, float]
type Conformer = tuple[npt.NDArray[np.float16], float]
type _Index = DenseIndex | ShapesIndex | SequenceIndex


@dataclass
class FingerprintedEntry:
    """SMILES string augmented with a potentially hybrid fingerprint of known `FingerprintShape` shape."""

    smiles: str | None
    fingerprint: npt.NDArray[np.uint8]
    key: int | None = None

    @staticmethod
    def from_table_row(table: pa.Table, row: int, shape: FingerprintShape) -> FingerprintedEntry:
        fingerprint = np.zeros(shape.nbytes, dtype=np.uint8)
        for name, offset, width in shape.columns():
            fingerprint[offset : offset + width] = table[name][row].as_buffer()
        return FingerprintedEntry(smiles=table["smiles"][row].as_py(), fingerprint=fingerprint)

    @staticmethod
    def from_parts(
        smiles: str | None,
        maccs: npt.NDArray[np.uint8] | None,
        ecfp4: npt.NDArray[np.uint8] | None,
        fcfp4: npt.NDArray[np.uint8] | None,
        shape: FingerprintShape,
    ) -> FingerprintedEntry:
        fingerprint = np.zeros(shape.nbytes, dtype=np.uint8)
        parts = {"maccs": maccs, "ecfp4": ecfp4, "fcfp4": fcfp4}
        for name, offset, width in shape.columns():
            part = parts[name]
            assert part is not None
            fingerprint[offset : offset + width] = part
        return FingerprintedEntry(smiles=smiles, fingerprint=fingerprint)


def inchikey_of(key: bytes) -> tuple[str, int]:
    """InChIKey and enhanced-stereo flag packed into a small-molecule `key`.

    The key is an RFC 9562 UUIDv8 as 16 big-endian bytes. Its 122 custom bits hold a 117-bit payload
    `P << 2 | flag`, zero-extended and placed big-endian around the version and variant fields. `P` is the
    22 InChIKey block letters as one base-26 number, then 1 bit for the standard flag, 5 for the version
    letter and 5 for protonation. `flag` marks CXSMILES enhanced-stereo groups: 0 for none or only absolute,
    1 for AND groups, 2 for OR groups, 3 for both.
    """
    value = int.from_bytes(key, "big")
    payload = (value >> 80) << 74 | ((value >> 64) & 0xFFF) << 62 | value & ((1 << 62) - 1)
    flag, packed = payload & 3, payload >> 2
    protonation, packed = packed & 31, packed >> 5
    version, packed = packed & 31, packed >> 5
    standard, packed = packed & 1, packed >> 1
    letters = ""
    for _ in range(22):
        packed, letter = divmod(packed, 26)
        letters = chr(65 + letter) + letters
    return f"{letters[:14]}-{letters[14:]}{'S' if standard else 'N'}{chr(65 + version)}-{chr(65 + protonation)}", flag


def open_graph[Index: _Index](
    kind: type[Index], path: GraphPath, residency: GraphResidency, *, executor: Executor
) -> Index:
    """Open a SafeGraphs checkpoint with the appropriate native executor.

    Load into host memory with `"ram"`, load onto the GPU with `"vram"`,
    or serve the graph directly from disk with `"nvme"`.
    """
    if residency == "ram":
        index = kind.load_ram(path, executor=executor)
    elif residency == "vram":
        index = kind.load_vram(path, executor=executor)
    elif residency == "nvme":
        index = kind.view_nvme(path, executor=executor)
    else:
        raise ValueError(f"Unknown graph residency: {residency}")
    return cast("Index", index)


def _cached_executor(cache: dict[GraphResidency, Executor], residency: GraphResidency) -> Executor:
    if (executor := cache.get(residency)) is not None:
        return executor
    match residency:
        case "ram":
            executor = Executor.for_ram()
        case "vram":
            executor = Executor.for_vram()
        case "nvme":
            executor = Executor.for_nvme()
        case _:
            raise ValueError(f"Unknown graph residency: {residency}")
    return cache.setdefault(residency, executor)


def _cached_graph[Index: _Index](
    cache: dict[GraphResidency, Index],
    kind: type[Index],
    path: GraphPath,
    residency: GraphResidency,
    executor: Executor,
) -> Index:
    if (index := cache.get(residency)) is not None:
        return index
    return cache.setdefault(residency, open_graph(kind, path, residency, executor=executor))


def _owned_matches(matches: Matches) -> list[list[SearchMatch]]:
    return [[(key.bytes, distance) for key, distance in matches[row]] for row in range(len(matches))]


def is_fingerprint_shard(filename: str) -> bool:
    """Whether a `parquet/` entry is a 2D fingerprint shard rather than a `*.3D.parquet` conformer shard.

    Both families share the directory and the stem, so a bare `*.parquet` glob picks up conformer shards
    too — and their stems parse as a duplicate `first_key` pointing at a `.3D.smi` that does not exist.
    """
    return filename.endswith(".parquet") and ".3D." not in filename


def shard_name(directory: GraphPath, from_index: int, to_index: int, kind: str) -> str:
    """Generate standardized shard filename with zero-padded indices."""
    return os.path.join(directory, kind, f"{from_index:0>10}-{to_index:0>10}.{kind}")


def write_table(table: pa.Table, path_out: GraphPath) -> None:
    """Write PyArrow table to Parquet file with optimized settings for molecular data."""
    pq.write_table(
        table,
        path_out,
        write_statistics=False,
        store_schema=True,
        use_dictionary=False,
    )


@contextmanager
def atomic_output(destination: str | os.PathLike[str]) -> Iterator[Path]:
    """Publish a completed output on the destination's filesystem."""
    destination = Path(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.") as directory:
        temporary = Path(directory) / destination.name
        yield temporary
        temporary.replace(destination)


@dataclass
class FingerprintedShard:
    """Potentially cached table and smiles path containing up to `SHARD_SIZE` entries."""

    first_key: int
    name: str

    table_path: GraphPath
    smiles_path: GraphPath
    conformers_path: GraphPath
    table_cached: pa.Table | None = None
    smiles_caches: sz.Strings | None = None

    @cached_property
    def num_rows(self) -> int:
        """Number of rows stored, which can be smaller than the stem's range."""
        return int(pq.read_metadata(self.table_path).num_rows)

    @property
    def is_complete(self) -> bool:
        """Whether the shard has its required Parquet table."""
        return Path(self.table_path).is_file()

    @property
    def table(self) -> pa.Table:
        return self.load_table()

    @property
    def smiles(self) -> sz.Strings:
        return self.load_smiles()

    def load_table(self, columns: list[str] | None = None, view: bool = False) -> pa.Table:
        """Read the shard with optional column projection and memory mapping.

        A full read with `view=False` caches the table for subsequent calls.
        """
        if columns is not None or view:
            return pq.read_table(self.table_path, memory_map=view, columns=columns)
        if self.table_cached is None:
            self.table_cached = pq.read_table(self.table_path)
        return self.table_cached

    def load_smiles(self) -> sz.Strings:
        """Read the optional SMILES sidecar into a StringZilla tape."""
        if self.smiles_caches is None:
            self.smiles_caches = sz.String(sz.File(os.fspath(self.smiles_path))).splitlines()
        return self.smiles_caches


@dataclass
class FingerprintedDataset:
    """Sharded small-molecule collection with its fingerprints, conformers and graphs."""

    directory: GraphPath | None
    shards: list[FingerprintedShard]
    shape: FingerprintShape | None = None
    _executors: dict[GraphResidency, Executor] = field(default_factory=dict, init=False, repr=False)
    _dense: dict[GraphResidency, DenseIndex] = field(default_factory=dict, init=False, repr=False)
    _shapes: dict[GraphResidency, ShapesIndex] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def open(
        cls,
        directory: GraphPath | None,
        shape: FingerprintShape | None = None,
        max_shards: int | None = None,
    ) -> Self:
        """List the shards of a collection; graphs load on the first `graph` or `search` call.

        Args:
            directory: Collection root holding the `parquet/` subdirectory and the graphs
            shape: Default fingerprint layout for `head`
            max_shards: Optional limit on number of shards to load (useful for testing)
        """

        if directory is None:
            return cls(directory=None, shards=[], shape=shape)
        if max_shards is not None and max_shards < 0:
            raise ValueError("max_shards must be nonnegative")

        root = Path(directory)
        filenames = sorted(
            (path for path in (root / "parquet").iterdir() if is_fingerprint_shard(path.name)),
            key=lambda path: int(path.stem.partition("-")[0]),
        )
        if max_shards is not None:
            filenames = filenames[:max_shards]
        shards = [
            FingerprintedShard(
                first_key=int(path.stem.partition("-")[0]),
                name=path.stem,
                table_path=path,
                smiles_path=root / "smiles" / f"{path.stem}.smi",
                conformers_path=path.with_suffix(".3D.parquet"),
            )
            for path in filenames
        ]
        return cls(directory=root, shards=shards, shape=shape)

    def shard_containing(self, key: int) -> FingerprintedShard:
        """Find the shard containing a given key/index, or raise if none does."""
        for shard in self.shards:
            offset = key - shard.first_key
            if 0 <= offset < SHARD_SIZE and offset < shard.num_rows:
                return shard
        raise KeyError(f"No shard contains key {key}")

    def head(
        self,
        max_rows: int,
        shape: FingerprintShape | None = None,
        shuffle: bool = False,
    ) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.uint64], npt.NDArray[np.uint8]] | None:
        """Read the first rows available locally without opening a graph.

        Args:
            max_rows: Maximum number of molecules to read.
            shape: Fingerprint columns to read, defaulting to the dataset shape or ECFP4.
            shuffle: Apply a deterministic shuffle to the rows selected for the preview.

        Returns:
            Arrays of SMILES, collection row addresses, and packed fingerprints,
            or `None` when the collection has no directory.
        """
        if self.directory is None:
            return None
        if max_rows < 0:
            raise ValueError("max_rows must be nonnegative")
        shape = shape or self.shape or FingerprintShape(include_ecfp4=True)
        columns = list(shape.columns())
        projection = ["smiles", *(name for name, _, _ in columns)]

        total = 0
        for shard in self.shards:
            if total == max_rows:
                break
            total = min(max_rows, total + shard.num_rows)
        smiles = np.empty(total, dtype=object)
        keys = np.empty(total, dtype=np.uint64)
        fingers = np.zeros((total, shape.nbytes), dtype=np.uint8)
        position = 0
        for shard in self.shards:
            if position == total:
                break
            with pq.ParquetFile(shard.table_path) as file:
                local_row = 0
                for block in file.iter_batches(batch_size=min(total - position, BATCH_SIZE), columns=projection):
                    batch = block.slice(0, total - position)
                    rows = batch.num_rows
                    target = slice(position, position + rows)
                    smiles[target] = batch["smiles"].to_pylist()
                    first = shard.first_key + local_row
                    keys[target] = np.arange(first, first + rows, dtype=np.uint64)
                    for name, offset, width in columns:
                        values = batch[name]
                        if values.null_count:
                            raise ValueError(f"{name} has missing fingerprints in {shard.table_path}")
                        packed = np.frombuffer(
                            values.buffers()[1], dtype=np.uint8, offset=values.offset * width, count=rows * width
                        ).reshape(rows, width)
                        fingers[target, offset : offset + width] = packed
                    position += rows
                    local_row += rows
                    if position == total:
                        break
        if shuffle:
            permutation = np.random.default_rng(SEED).permutation(total)
            smiles, keys, fingers = smiles[permutation], keys[permutation], fingers[permutation]
        return smiles, keys, fingers

    def _graph_path(self, name: Literal["ecfp4", "chamfer"]) -> Path:
        if self.directory is None:
            raise ValueError("A collection directory is required to open a graph")
        return Path(self.directory) / f"index-{name}.safegraphs"

    @overload
    def graph(
        self, name: Literal["ecfp4"] = "ecfp4", residency: GraphResidency = "ram"
    ) -> tuple[DenseIndex, Executor]: ...

    @overload
    def graph(self, name: Literal["chamfer"], residency: GraphResidency = "ram") -> tuple[ShapesIndex, Executor]: ...

    def graph(
        self, name: Literal["ecfp4", "chamfer"] = "ecfp4", residency: GraphResidency = "ram"
    ) -> tuple[DenseIndex | ShapesIndex, Executor]:
        """The `index-<name>.safegraphs` graph, `ecfp4` or `chamfer`, and its executor, cached per residency."""
        path = self._graph_path(name)
        executor = _cached_executor(self._executors, residency)
        if name == "ecfp4":
            return _cached_graph(self._dense, DenseIndex, path, residency, executor), executor
        if name == "chamfer":
            return _cached_graph(self._shapes, ShapesIndex, path, residency, executor), executor
        raise ValueError(f"Unknown molecule graph: {name}")

    def search(
        self,
        smiles: str,
        count: int = 10,
        expansion: int = 0,
        residency: GraphResidency = "ram",
    ) -> list[SearchMatch]:
        """Molecules nearest to `smiles` in the ECFP4 graph as `(key, Hamming distance)`."""
        return self.search_batch([smiles], count, expansion, residency)[0]

    def search_batch(
        self,
        smiles: list[str],
        count: int = 10,
        expansion: int = 0,
        residency: GraphResidency = "ram",
    ) -> list[list[SearchMatch]]:
        """Search ECFP4 fingerprints in one call, returning one list of matches per SMILES."""
        fingerprints = np.empty((len(smiles), MORGAN_BYTES), dtype=np.uint8)
        for row, query in enumerate(smiles):
            molecule = Chem.MolFromSmiles(query)
            if molecule is None:
                raise ValueError(f"Invalid SMILES at query {row}")
            fingerprints[row] = packed_ecfp4(molecule)
        return self.search_fingerprints(fingerprints, count, expansion, residency)

    def search_fingerprints(
        self,
        fingerprints: npt.NDArray[np.uint8],
        count: int = 10,
        expansion: int = 0,
        residency: GraphResidency = "ram",
        *,
        executor: Executor | None = None,
        arena: Arena | None = None,
    ) -> list[list[SearchMatch]]:
        """Search a C-contiguous uint8 matrix with one 256-byte ECFP4 fingerprint per row.

        Pass a compatible executor and arena to reuse native resources between calls.
        The returned keys and distances remain valid when the arena is reused.
        """
        if (
            fingerprints.dtype != np.uint8
            or fingerprints.ndim != 2
            or fingerprints.shape[1] != MORGAN_BYTES
            or not fingerprints.flags.c_contiguous
        ):
            raise ValueError(f"Expected a C-contiguous uint8 matrix with {MORGAN_BYTES} ECFP4 bytes per row")
        if len(fingerprints) == 0:
            return []
        if executor is None:
            executor = _cached_executor(self._executors, residency)
        graph = _cached_graph(self._dense, DenseIndex, self._graph_path("ecfp4"), residency, executor)
        if residency == "vram":
            if arena is None:
                arena = Arena(executor)
            if arena.describe().host_access == HostAccess.REFUSED:
                raise ValueError("This GPU cannot expose dense matches to Python; use graph() and device buffers")
        # These host buffers use the buffer protocol so NumPy never receives a device stream.
        matches = graph.on(executor).search(
            memoryview(fingerprints), count, arena, expansion_factor=expansion, dtype=Scalar.U1X8
        )
        return _owned_matches(matches)

    def search_shapes(
        self,
        points: npt.ArrayLike,
        count: int = 10,
        expansion: int = 0,
        residency: GraphResidency = "ram",
    ) -> list[SearchMatch]:
        """Find the lowest-energy conformers nearest to a centered `(n, 3)` cloud by Chamfer distance."""
        return self.search_shapes_batch([points], count, expansion, residency)[0]

    def search_shapes_batch(
        self,
        points: list[npt.ArrayLike],
        count: int = 10,
        expansion: int = 0,
        residency: GraphResidency = "ram",
    ) -> list[list[SearchMatch]]:
        """Search centered `(n, 3)` clouds of varying sizes by Chamfer distance.

        Returns one list of `(key, distance)` matches per query cloud, in input order.
        """
        if not points:
            return []
        clouds = [memoryview(np.ascontiguousarray(cloud, dtype=np.float16)) for cloud in points]
        graph, executor = self.graph("chamfer", residency)
        # Basic VRAM searches already stage scores on the host.
        arena = Arena() if residency == "vram" else None
        return _owned_matches(graph.on(executor).search(clouds, count, arena, expansion_factor=expansion))

    def lookup(self, keys: Collection[bytes]) -> dict[bytes, tuple[str, int]]:
        """Find each requested key's first SMILES and its row address in this collection."""
        pending = set(keys)
        found: dict[bytes, tuple[str, int]] = {}
        wanted = pa.array(list(pending), type=pa.binary(16))
        for shard in self.shards:
            if not pending:
                break
            row_start = shard.first_key
            with pq.ParquetFile(shard.table_path) as file:
                for batch in file.iter_batches(columns=["key", "smiles"]):
                    batch_keys = batch["key"]
                    if isinstance(batch_keys, pa.ExtensionArray):
                        batch_keys = batch_keys.storage
                    rows = pc.indices_nonzero(pc.is_in(batch_keys, value_set=wanted))
                    for row in rows.to_pylist():
                        key = batch_keys[row].as_py()
                        if key in pending:
                            found[key] = (batch["smiles"][row].as_py(), row_start + row)
                            pending.remove(key)
                    if not pending:
                        break
                    row_start += batch.num_rows
        return found

    def conformer(self, key: int) -> Conformer | None:
        """Read the lowest-energy conformer at a collection row address.

        Returns `(xyz, energy)` or `None` when the local shard has no geometry for the row.
        The centered coordinates are in angstroms and follow the atom order of the
        molecule's largest fragment after RDKit's `AddHs`. Energy is in kcal/mol.
        """
        return self.conformers([key])[key]

    def conformers(self, rows: Collection[int]) -> dict[int, Conformer | None]:
        """Read the lowest-energy conformer for each requested collection row address.

        Each relevant Parquet row group is read once. The result maps addresses to
        `(xyz, energy)` or `None` with the same conventions as `conformer`.
        """
        by_file: dict[Path, list[tuple[int, int]]] = defaultdict(list)
        found: dict[int, Conformer | None] = dict.fromkeys(rows)
        for row in found:
            shard = self.shard_containing(row)
            by_file[Path(shard.conformers_path)].append((row - shard.first_key, row))

        for path, requested in by_file.items():
            if not path.is_file():
                continue
            with pq.ParquetFile(path) as file:
                starts = _row_group_starts(file)
                by_group: dict[int, list[tuple[int, int]]] = defaultdict(list)
                for local, row in requested:
                    group, offset = _row_in_group(starts, local)
                    by_group[group].append((offset, row))

                for group, entries in by_group.items():
                    table = file.read_row_group(group, columns=["points", "n_atoms", "energies"])
                    for offset, row in entries:
                        energy = table["energies"][offset]
                        if not energy.is_valid or len(energy.values) == 0:
                            continue
                        n_atoms = table["n_atoms"][offset].as_py()
                        points = table["points"][offset].values.slice(0, n_atoms).flatten()
                        cloud = points.to_numpy(zero_copy_only=True).reshape(-1, 3).copy()
                        found[row] = (cloud, float(energy.values[0].as_py()))
        return found

    def __len__(self) -> int:
        return sum(shard.num_rows for shard in self.shards)

    def random_smiles(self) -> str:
        """Get a random SMILES string from the dataset."""
        sizes = [shard.num_rows for shard in self.shards]
        if not any(sizes):
            raise ValueError("The collection has no local molecule rows")
        shard = random.choices(self.shards, weights=sizes, k=1)[0]
        row = random.randrange(shard.num_rows)
        return cast("str", read_row(shard.table_path, row, columns=["smiles"])["smiles"][0].as_py())


def sequence_key(sequence: str) -> bytes:
    """MD5 of the uppercase ASCII sequence, the `key` column of the protein and antibody subsets."""
    return hashlib.md5(sequence.upper().encode("ascii")).digest()


def pair_key(heavy: str, light: str) -> bytes:
    """Key of a paired antibody cell, the MD5 of the heavy chain key followed by the light chain key."""
    return hashlib.md5(sequence_key(heavy) + sequence_key(light)).digest()


def _row_group_starts(file: pq.ParquetFile) -> list[int]:
    counts = (file.metadata.row_group(group).num_rows for group in range(file.num_row_groups))
    return list(accumulate(counts, initial=0))


def _row_in_group(starts: list[int], row: int) -> tuple[int, int]:
    if not 0 <= row < starts[-1]:
        raise IndexError(f"Row {row} outside {starts[-1]} rows")
    group = bisect.bisect_right(starts, row) - 1
    return group, row - starts[group]


def read_row(path: GraphPath, row: int, columns: list[str] | None = None) -> pa.Table:
    """Single-row table at `row` of a Parquet file, decoding only the row group that holds it."""
    with pq.ParquetFile(path) as file:
        group, offset = _row_in_group(_row_group_starts(file), row)
        return file.read_row_group(group, columns=columns).slice(offset, 1)


@dataclass
class SequenceDataset:
    """Row-addressed reader for the `alphafold`, `oas-unpaired` and `oas-paired` sequence subsets."""

    directory: GraphPath
    stems: list[str]
    starts: list[int]
    row_counts: list[int] = field(default_factory=list, kw_only=True)
    checkpoint: GraphPath | None = field(default=None, kw_only=True)
    _executors: dict[GraphResidency, Executor] = field(default_factory=dict, init=False, repr=False)
    _graphs: dict[GraphResidency, SequenceIndex] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.starts) == len(self.stems) + 1 and not self.row_counts:
            self.row_counts = [end - start for start, end in pairwise(self.starts)]
            self.starts = self.starts[:-1]

    @classmethod
    def open(cls, directory: GraphPath, *, checkpoint: GraphPath | None = None) -> Self:
        """List the 2D stems under `directory/parquet` and their row counts from the Parquet footers."""
        root = Path(directory)
        files = sorted(
            (path for path in (root / "parquet").iterdir() if is_fingerprint_shard(path.name)),
            key=lambda path: int(path.stem.partition("-")[0]),
        )
        return cls(
            root,
            [path.stem for path in files],
            [int(path.stem.partition("-")[0]) for path in files],
            row_counts=[pq.read_metadata(path).num_rows for path in files],
            checkpoint=checkpoint,
        )

    def __len__(self) -> int:
        return sum(self.row_counts)

    def locate(self, index: int) -> tuple[str, int]:
        """Stem holding the dataset-wide row `index` and the row's position inside it."""
        position = bisect.bisect_right(self.starts, index) - 1
        if position < 0 or (offset := index - self.starts[position]) >= self.row_counts[position]:
            raise IndexError(f"Row {index} is outside the downloaded stems")
        return self.stems[position], offset

    def row(self, index: int) -> dict[str, object]:
        """All 2D columns of one row, with dictionary columns decoded to strings."""
        stem, row = self.locate(index)
        table = read_row(Path(self.directory) / "parquet" / f"{stem}.parquet", row)
        return cast("dict[str, object]", table.to_pylist()[0])

    def structure(self, index: int) -> tuple[npt.NDArray[np.float16], npt.NDArray[np.uint8] | None]:
        """Cα coordinates of an `alphafold` row as `(n, 3)` float16 and its per-residue pLDDT, None when absent."""
        stem, row = self.locate(index)
        path = Path(self.directory) / "parquet" / f"{stem}.3D.parquet"
        with pq.ParquetFile(path) as file:
            group, offset = _row_in_group(_row_group_starts(file), row)
            columns = ["points", "plddt"] if "plddt" in file.schema_arrow.names else ["points"]
            table = file.read_row_group(group, columns=columns)
        points = table["points"][offset].values.flatten().to_numpy(zero_copy_only=True).reshape(-1, 3).copy()
        if "plddt" not in columns or not table["plddt"][offset].is_valid:
            return points, None
        return points, table["plddt"][offset].values.to_numpy(zero_copy_only=True).copy()

    @property
    def graph_path(self) -> str:
        """Protein-alignment graph under BLOSUM62 over the distinct keys, opened by `graph`.

        Large subsets keep a JSON manifest beside its graph parts.
        """
        if self.checkpoint is not None:
            return os.fspath(self.checkpoint)
        return os.fspath(Path(self.directory) / "index-protein-alignment.safegraphs")

    def graph(self, residency: GraphResidency = "ram") -> tuple[SequenceIndex, Executor]:
        """The protein-alignment graph and its executor, cached per residency."""
        executor = _cached_executor(self._executors, residency)
        return _cached_graph(self._graphs, SequenceIndex, self.graph_path, residency, executor), executor

    def search(
        self,
        sequences: list[str],
        count: int = 10,
        expansion: int = 0,
        residency: GraphResidency = "ram",
    ) -> list[list[SearchMatch]]:
        """Nearest distinct sequences to each query as `(key, alignment distance)`, one list per query."""
        if not sequences:
            return []
        graph, executor = self.graph(residency)
        arena = Arena() if residency == "vram" else None
        return _owned_matches(graph.on(executor).search(sequences, count, arena, expansion_factor=expansion))
