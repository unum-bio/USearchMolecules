"""SMILES Export - Extract SMILES strings from Parquet to .smi files.

Exports SMILES strings from Parquet files into newline-delimited .smi files
for faster parsing with StringZilla and compatibility with other cheminformatics tools.

Input:
    - data/{dataset}/parquet/*.parquet - Parquet files with SMILES column

Output:
    - data/{dataset}/smiles/*.smi - Newline-delimited SMILES files (one per shard)

Format:
    - Each .smi file contains one SMILES string per line
    - No headers, no delimiters, just raw SMILES strings
    - Ideal for StringZilla memory-mapped file access
    - Compatible with standard cheminformatics tools (RDKit, OpenBabel, CDK)

Usage:

    uv run python -m usearchmolecules.prep_smiles
    uv run python -m usearchmolecules.prep_smiles --datasets example
    uv run python -m usearchmolecules.prep_smiles --datasets example pubchem

Project: USearchMolecules
File: usearchmolecules/prep_smiles.py
Author: Ash Vardanian
Date: November 18, 2023
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore[import-untyped]
from tqdm import tqdm  # type: ignore[import-untyped]

from usearchmolecules.dataset import FingerprintedDataset, atomic_output

logger = logging.getLogger(__name__)


def export_smiles(data: FingerprintedDataset, *, progress: bool = False) -> None:
    for shard in tqdm(data.shards, disable=not progress):
        destination = Path(shard.smiles_path)
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (
            atomic_output(destination) as temporary,
            pq.ParquetFile(shard.table_path) as source,
            temporary.open("w", encoding="utf-8", newline="\n") as output,
        ):
            for batch in source.iter_batches(columns=["smiles"]):
                for smiles in batch.column(0).to_pylist():
                    if smiles is None or "\n" in smiles or "\r" in smiles:
                        raise ValueError(f"Invalid SMILES line in {shard.table_path}: {smiles!r}")
                    output.write(smiles + "\n")


main_epilog = """
Examples:
  # Process all available datasets
  uv run python -m usearchmolecules.prep_smiles

  # Process specific dataset
  uv run python -m usearchmolecules.prep_smiles --datasets example
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Export SMILES strings from Parquet to .smi files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=main_epilog,
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["example", "pubchem", "gdb13", "real"],
        default=["example", "pubchem", "gdb13", "real"],
        help="Which datasets to process (default: all available)",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    logger.info("Exporting SMILES strings to .smi files")
    logger.info(f"Datasets: {', '.join(args.datasets)}")

    for dataset_name in args.datasets:
        dataset_path = Path("data") / dataset_name
        if not (dataset_path / "parquet").is_dir():
            logger.warning("Skipping %s: %s has no Parquet shards", dataset_name, dataset_path)
            continue
        logger.info("Exporting %s", dataset_name)
        export_smiles(FingerprintedDataset.open(dataset_path), progress=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
