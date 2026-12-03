"""Initial Data Preparation - Convert raw datasets to Parquet shards.

Converts raw molecular datasets from various sources into standardized Parquet files,
with up to 1 million molecules per shard for efficient parallel processing.

Input:
    - PubChem: unpacked CID-SMILES (tab-delimited, CID + SMILES)
    - GDB13: 13 .smi files unpacked from gdb13.tgz
    - Enamine REAL: *.cxsmiles.bz2 (extended SMILES with metadata)

The `example` subset is drawn from the three above rather than converted from a raw
source, so `prep_sample` builds it instead of this script.

Output:
    - data/{dataset}/parquet/*.parquet - Shards with 'smiles' column

Usage:

    uv run python -m usearchmolecules.prep_parquet
    uv run python -m usearchmolecules.prep_parquet --datasets pubchem
    uv run python -m usearchmolecules.prep_parquet --datasets pubchem --processes 8

Project: USearchMolecules
File: usearchmolecules/prep_parquet.py
Author: Ash Vardanian
Date: November 18, 2023
"""

import argparse
import bz2
import logging
import os
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from stringzilla import File, String, Strings

from usearchmolecules.dataset import BATCH_SIZE, SEED, SHARD_SIZE, atomic_output, shard_name

logger = logging.getLogger(__name__)


@dataclass
class RawDataset:
    lines: Strings
    extractor: Callable[[str], str | None]

    def count_lines(self) -> int:
        return len(self.lines)

    def smiles(self, row_idx: int) -> str | None:
        return self.extractor(str(self.lines[row_idx]))

    def smiles_slice(self, count_to_skip: int, max_count: int) -> list[tuple[int, str]]:
        result = []

        count_lines = len(self.lines)
        for row_idx in range(count_to_skip, count_lines):
            smiles = self.smiles(row_idx)
            if smiles:
                result.append((row_idx, smiles))
                if len(result) >= max_count:
                    return result

        return result


def _shuffled_lines(paths: list[str]) -> Strings:
    """Read newline-delimited files into a StringZilla tape shuffled by `SEED`.

    Map a single file directly. With multiple files, concatenate their contents
    in memory before splitting and shuffling the lines.
    """
    if len(paths) == 1:
        return String(File(paths[0])).splitlines().shuffled(SEED)
    chunks = []
    for path in paths:
        content = str(String(File(path)))
        chunks.append(content if content.endswith("\n") else content + "\n")
    merged = "".join(chunks)
    chunks.clear()
    return String(merged).splitlines().shuffled(SEED)


def pubchem(directory: str | os.PathLike[str], filename: str = "CID-SMILES") -> RawDataset:
    """Load PubChem CID-SMILES, keeping the tab-delimited SMILES field, shuffled by SEED."""
    lines = _shuffled_lines([os.path.join(directory, filename)])

    def extractor(row: str) -> str | None:
        row = row.strip("\n")
        if "\t" in row:
            return row.split("\t")[-1]
        return None

    return RawDataset(lines=lines, extractor=extractor)


def gdb13(directory: str | os.PathLike[str]) -> RawDataset:
    """Load the 13 GDB13 .smi files into one shuffled tape."""
    lines = _shuffled_lines([os.path.join(directory, f"{i}.smi") for i in range(1, 14)])

    def extractor(row: str) -> str | None:
        row = row.strip("\n")
        return row if row else None

    return RawDataset(lines=lines, extractor=extractor)


def real(directory: str | os.PathLike[str]) -> RawDataset:
    """Enamine REAL dataset only requires both cleanup and concatenating

    This dataset is so large, that we split the process into a few steps.

    1.  Decompress `.cxsmiles.bz2` files into `.cxsmiles`.
    2.  Wipe metadata, exporting `.smiles` files, reducing size by 3x.
    3.  Load all the `.smiles` files with StringZilla, split, random shuffle.
    """

    filenames = [
        "Enamine_REAL_HAC_6_21_420M_CXSMILES",
        "Enamine_REAL_HAC_22_23_471M_CXSMILES",
        "Enamine_REAL_HAC_24_394M_CXSMILES",
        "Enamine_REAL_HAC_25_557M_CXSMILES",
        "Enamine_REAL_HAC_26_833M_Part_1_CXSMILES",
        "Enamine_REAL_HAC_26_833M_Part_2_CXSMILES",
        "Enamine_REAL_HAC_27_1.1B_Part_1_CXSMILES",
        "Enamine_REAL_HAC_27_1.1B_Part_2_CXSMILES",
        "Enamine_REAL_HAC_28_1.2B_Part_1_CXSMILES",
        "Enamine_REAL_HAC_28_1.2B_Part_2_CXSMILES",
        "Enamine_REAL_HAC_29_38_988M_Part_1_CXSMILES",
        "Enamine_REAL_HAC_29_38_988M_Part_2_CXSMILES",
    ]

    directory = Path(directory)
    for filename in filenames:
        archive = directory / (filename + ".cxsmiles.bz2")
        decompressed = directory / (filename + ".cxsmiles")
        destination = directory / (filename + ".smiles")
        if destination.exists():
            continue
        if not decompressed.exists():
            logger.info("Decompressing %s", archive.name)
            with (
                atomic_output(decompressed) as temporary,
                bz2.open(archive, "rb") as compressed,
                temporary.open("wb") as output,
            ):
                shutil.copyfileobj(compressed, output, length=1 << 20)

        with (
            atomic_output(destination) as temporary,
            decompressed.open("rb") as source,
            temporary.open("wb") as output,
        ):
            next(source, None)
            for line in source:
                smiles, tab, _ = line.partition(b"\t")
                if tab and len(smiles) > 1:
                    output.write(smiles + b"\n")

    lines = _shuffled_lines([os.path.join(directory, filename + ".smiles") for filename in filenames])
    logger.info(f"Loaded {len(lines):,} molecules across {len(filenames)} files")

    def extractor(row: str) -> str:
        return row

    return RawDataset(lines=lines, extractor=extractor)


def export_parquet_shard(
    dataset: RawDataset,
    directory: str | os.PathLike[str],
    shard_index: int,
    shards_count: int,
    rows_per_part: int = SHARD_SIZE,
) -> None:
    os.makedirs(os.path.join(directory, "parquet"), exist_ok=True)
    lines_count = dataset.count_lines()
    schema = pa.schema([pa.field("smiles", pa.string(), nullable=False)])
    for start_row in range(shard_index * rows_per_part, lines_count, shards_count * rows_per_part):
        end_row = start_row + rows_per_part
        path_out = Path(shard_name(directory, start_row, end_row, "parquet"))
        if path_out.exists():
            logger.info("Skipping existing shard: %s", path_out)
            continue

        rows = (smiles for row in range(start_row, min(end_row, lines_count)) if (smiles := dataset.smiles(row)))
        with (
            atomic_output(path_out) as temporary,
            pq.ParquetWriter(temporary, schema, write_statistics=False, use_dictionary=False) as writer,
        ):
            for batch in batched(rows, BATCH_SIZE):
                writer.write_batch(pa.record_batch([pa.array(batch, type=pa.string())], schema=schema))
        logger.info("Completed molecules %s-%s / %s", start_row, end_row, lines_count)


def export_parquet_shards(
    dataset: RawDataset,
    directory: str | os.PathLike[str],
    processes: int = 1,
) -> None:
    dataset_size = dataset.count_lines()
    logger.info("Loaded %s lines", f"{dataset_size:,}")
    workers = min(processes, -(-dataset_size // SHARD_SIZE))
    if workers <= 1:
        export_parquet_shard(dataset, directory, 0, 1)
        return

    # The shuffled StringZilla tape stays shared in one process.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(export_parquet_shard, dataset, directory, index, workers) for index in range(workers)]
        for task in tasks:
            task.result()


main_epilog = """
Examples:
  # Process all available datasets
  uv run python -m usearchmolecules.prep_parquet

  # Process specific dataset
  uv run python -m usearchmolecules.prep_parquet --datasets pubchem

  # Use specific number of processes
  uv run python -m usearchmolecules.prep_parquet --processes 16
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Convert raw molecular datasets to Parquet shards",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=main_epilog,
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["pubchem", "gdb13", "real"],
        default=["pubchem", "gdb13", "real"],
        help="Which datasets to process (default: all available)",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=max((os.cpu_count() or 1) - 4, 1),
        help="Number of parallel shard writers",
    )

    args = parser.parse_args(argv)
    if args.processes < 1:
        parser.error("--processes must be positive")
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    logger.info("Converting raw datasets to Parquet")
    logger.info(f"Datasets: {', '.join(args.datasets)} | Processes: {args.processes}")

    dataset_loaders: dict[str, Callable[[Path], RawDataset]] = {"pubchem": pubchem, "gdb13": gdb13, "real": real}

    for dataset_name in args.datasets:
        dataset_path = Path("data") / dataset_name
        if not dataset_path.is_dir():
            logger.warning("Skipping %s: directory %s is missing", dataset_name, dataset_path)
            continue
        logger.info("Converting %s", dataset_name)
        dataset = dataset_loaders[dataset_name](dataset_path)
        export_parquet_shards(dataset, dataset_path, args.processes)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
