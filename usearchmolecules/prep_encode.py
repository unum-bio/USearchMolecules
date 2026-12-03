"""Fingerprint Generation - Add molecular fingerprints to Parquet files.

Augments Parquet files with molecular fingerprints computed using RDKit and CDK,
enabling similarity search and clustering operations.

Input:
    - data/{dataset}/parquet/*.parquet - Parquet files with 'smiles' column

Output:
    - Same Parquet files augmented with fingerprint columns:
      - maccs: MACCS keys (166 bits → 21 bytes)
      - ecfp4: Extended Connectivity FP diameter 4 (2048 bits → 256 bytes)
      - fcfp4: Functional Class FP diameter 4 (2048 bits → 256 bytes)
      - pubchem: PubChem fingerprints (881 bits → 111 bytes)

Usage:

    uv run python -m usearchmolecules.prep_encode
    uv run python -m usearchmolecules.prep_encode --datasets example
    uv run python -m usearchmolecules.prep_encode --datasets example --skip-cdk
    uv run python -m usearchmolecules.prep_encode --datasets example --processes 8

Project: USearchMolecules
File: usearchmolecules/prep_encode.py
Author: Ash Vardanian
Date: November 18, 2023
"""

import argparse
import logging
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import batched, chain
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from usearchmolecules.dataset import atomic_output, is_fingerprint_shard
from usearchmolecules.to_fingerprint import (
    MACCS_BYTES,
    MORGAN_BYTES,
    PUBCHEM_BYTES,
    smiles_to_maccs_ecfp4_fcfp4,
    smiles_to_pubchem,
)

logger = logging.getLogger(__name__)

FINGERPRINT_COLUMNS = ("smiles", "maccs", "ecfp4", "fcfp4", "pubchem")
_RDKIT_FIELDS = tuple(
    pa.field(name, pa.binary(width), nullable=False)
    for name, width in (("maccs", MACCS_BYTES), ("ecfp4", MORGAN_BYTES), ("fcfp4", MORGAN_BYTES))
)
_CDK_FIELDS = (pa.field("pubchem", pa.binary(PUBCHEM_BYTES), nullable=False),)

type EncodedBatch = tuple[tuple[list[bytes], ...], int]
type EncodeBatch = Callable[[Sequence[str]], EncodedBatch]
type Encoder = tuple[str, tuple[pa.Field, ...], EncodeBatch]


def _rdkit_fingerprints(batch: Sequence[str]) -> tuple[tuple[list[bytes], ...], int]:
    """Fingerprint a batch of SMILES, substituting zeros for inputs RDKit refuses."""
    maccs, ecfp4, fcfp4 = [], [], []
    refused = 0
    for smiles in batch:
        try:
            fingerprints = smiles_to_maccs_ecfp4_fcfp4(smiles)
            maccs_bytes, ecfp4_bytes, fcfp4_bytes = (fingerprint.tobytes() for fingerprint in fingerprints)
        except (TypeError, ValueError, RuntimeError):
            maccs_bytes = bytes(MACCS_BYTES)
            ecfp4_bytes = fcfp4_bytes = bytes(MORGAN_BYTES)
            refused += 1
        maccs.append(maccs_bytes)
        ecfp4.append(ecfp4_bytes)
        fcfp4.append(fcfp4_bytes)
    return (maccs, ecfp4, fcfp4), refused


def _cdk_fingerprints(batch: Sequence[str]) -> tuple[tuple[list[bytes], ...], int]:
    """Encode PubChem fingerprints, substituting zeros for inputs CDK refuses.

    The refusal count lets the shard writer reject a run that encoded no molecules.
    """
    from jpype import JException  # type: ignore[import-untyped]

    values, refused = [], 0
    for smiles in batch:
        try:
            values.append(smiles_to_pubchem(smiles)[0].tobytes())
        except (TypeError, ValueError, JException):
            values.append(bytes(PUBCHEM_BYTES))
            refused += 1
    return (values,), refused


_RDKIT = ("RDKit", _RDKIT_FIELDS, _rdkit_fingerprints)
_CDK = ("CDK", _CDK_FIELDS, _cdk_fingerprints)


def _encode_shard(
    path: str | os.PathLike[str],
    encoders: tuple[Encoder, ...] = (),
    *,
    normalize: bool = False,
    processes: int = 1,
) -> None:
    original = pq.read_schema(path)
    existing = set(original.names)
    fields = list(original)
    pending = []
    for name, encoder_fields, encode in encoders:
        missing = [(index, field) for index, field in enumerate(encoder_fields) if field.name not in existing]
        if missing:
            pending.append((name, encode, missing))
            fields.extend(field for _, field in missing)
    if normalize:
        positions = {name: index for index, name in enumerate(FINGERPRINT_COLUMNS)}
        fields.sort(key=lambda field: positions.get(field.name, len(positions)))
    schema = pa.schema(fields, metadata=original.metadata)
    if schema.equals(original, check_metadata=True):
        return

    refused = dict.fromkeys((name for name, _, _ in pending), 0)
    workers = max(1, processes)
    with atomic_output(path) as temporary, pq.ParquetFile(path) as source, ExitStack() as stack:
        dispatch: Callable[[EncodeBatch, Iterable[Sequence[str]]], Iterator[EncodedBatch]] = map
        if pending and workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")))
            dispatch = pool.map
        writer = stack.enter_context(pq.ParquetWriter(temporary, schema, write_statistics=False, use_dictionary=False))
        for batch in source.iter_batches():
            if not pending:
                writer.write_batch(batch.select(schema.names))
                continue
            columns = dict(zip(batch.schema.names, batch.columns, strict=True))
            smiles = columns["smiles"].to_pylist()
            chunk_size = max(1, -(-len(smiles) // workers))
            for name, encode, outputs in pending:
                chunks = list(dispatch(encode, batched(smiles, chunk_size)))
                refused[name] += sum(count for _, count in chunks)
                for index, field in outputs:
                    values = chain.from_iterable(chunk_columns[index] for chunk_columns, _ in chunks)
                    columns[field.name] = pa.array(values, type=field.type)
            writer.write_batch(pa.RecordBatch.from_arrays([columns[name] for name in schema.names], schema=schema))

        total = source.metadata.num_rows
        for name, count in refused.items():
            if total and total == count:
                raise RuntimeError(f"{name} refused every molecule in {path}")
            if total and count / total > 0.01:
                logger.warning("%s refused %s of %s molecules in %s", name, count, total, path)


def normalize_column_order(parquet_path: str | os.PathLike[str]) -> None:
    """Order fingerprint columns by `FINGERPRINT_COLUMNS` and preserve other fields."""
    _encode_shard(parquet_path, normalize=True)


def augment_with_rdkit(parquet_path: str | os.PathLike[str], processes: int = 1) -> None:
    """Write missing RDKit fingerprint columns."""
    _encode_shard(parquet_path, (_RDKIT,), processes=processes)


def augment_with_cdk(parquet_path: str | os.PathLike[str], processes: int = 1) -> None:
    """Write a missing PubChem fingerprint column."""
    _encode_shard(parquet_path, (_CDK,), processes=processes)


def augment_parquets_shard(
    parquet_dir: str | os.PathLike[str],
    augmentation: Callable[[Path], None],
    shard_index: int,
    shards_count: int,
) -> None:
    directory = Path(parquet_dir)
    paths = sorted(path for path in directory.iterdir() if is_fingerprint_shard(path.name))
    for path in paths[shard_index::shards_count]:
        augmentation(path)


def augment_parquet_shards(
    parquet_dir: str | os.PathLike[str],
    augmentation: Callable[[Path], None],
    processes: int = 1,
) -> None:
    directory = Path(parquet_dir)
    paths = sorted(path for path in directory.iterdir() if is_fingerprint_shard(path.name))
    workers = min(processes, len(paths))
    if workers <= 1:
        for path in paths:
            augmentation(path)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for path, _ in zip(paths, pool.map(augmentation, paths), strict=True):
            logger.info("Augmented shard %s", path.name)


main_epilog = """
Examples:
  # Process all available datasets
  uv run python -m usearchmolecules.prep_encode

  # Process specific dataset
  uv run python -m usearchmolecules.prep_encode --datasets example

  # Skip CDK fingerprints (faster, but no PubChem fingerprints)
  uv run python -m usearchmolecules.prep_encode --skip-cdk

  # Use specific number of processes
  uv run python -m usearchmolecules.prep_encode --processes 16
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Add molecular fingerprints to Parquet files",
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
    parser.add_argument(
        "--skip-cdk",
        action="store_true",
        help="Skip PubChem fingerprints (CDK is slow/requires Java)",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=max((os.cpu_count() or 1) - 4, 1),
        help="Number of parallel shard workers",
    )

    args = parser.parse_args(argv)
    if args.processes < 1:
        parser.error("--processes must be positive")
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    encoders = (_RDKIT,) if args.skip_cdk else (_RDKIT, _CDK)
    encode = partial(_encode_shard, encoders=encoders, normalize=True)
    for dataset in args.datasets:
        directory = Path("data") / dataset / "parquet"
        if not directory.is_dir():
            logger.warning("Skipping %s: directory %s is missing", dataset, directory)
            continue
        logger.info("Encoding %s", dataset)
        augment_parquet_shards(directory, encode, args.processes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
