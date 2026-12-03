"""3D Conformer Generation - Generate and optimize molecular conformers.

Generates 3D conformers using ETKDG (Experimental Torsion-angle Knowledge Distance Geometry)
and optionally optimizes them with MMFF94 force field, enabling structure-based analysis.

Input:
    - data/{dataset}/parquet/*.parquet - Parquet files with 'smiles' column

Output:
    - Same Parquet files augmented with conformer columns:
      - conformer_3d: binary V2000 MOL block of the selected conformer (2-5 KB per molecule)
      - conformer_energy: float64 MMFF94 energy in kcal/mol; 0.0 when unoptimized, inf when generation failed

Conformer Generation Methods:
    - ETKDGv3 (default): Knowledge-based distance geometry with torsion constraints
    - MMFF94: Force field optimization for energy minimization (optional, --optimizations N)
    - GPU: nvMolKit acceleration when --use-gpu is specified

MMFF94 Limitations & Fallback Behavior:
    MMFF94 force field has LIMITED COVERAGE and will fail for certain molecule types.
    This is EXPECTED BEHAVIOR, not an error.

    Unsupported molecule types:
    - Transition metals: Pd, Pt, Ir, Ru, Rh, Au, Ag, Fe, Co, Ni, Cu, Zn
    - Lanthanides/Actinides: La, Lu, Gd, Sm, Eu, U, Th
    - Unusual oxidation states: S_6+6, Mn3+2, Fe2+2, Pd3+2, etc.
    - Organometallics, coordination complexes, metallorganics

    Fallback behavior when MMFF fails:
    1. Keeps ETKDG-generated conformer (still chemically reasonable)
    2. Sets conformer_energy = 0.0 (indicates no optimization)
    3. Logs at DEBUG level (use logging.DEBUG to see details)
    4. Tracks failure in stats.molecules_failed (visible in progress bar)
    5. Continues processing remaining molecules

    Observed failure rates, molecules yielding no conformer at all:
    - GDB13: 0%
    - Enamine REAL: 0.01%
    - PubChem: 2.1%, concentrated in molecules above 100 atoms rather than in
      any element class; yield stays near 99.95% below 75 atoms

    Recommendation:
    - Use --optimizations for drug discovery (high success rate)
    - Skip optimization for catalysis/materials (low success rate)

Energy & Similarity:
    - Energy: MMFF94 force field energy in kcal/mol (lower = more stable)
    - Energy = 0.0: MMFF optimization was skipped (either disabled or failed)
    - Boltzmann weights: Population weights based on energy: exp(-ΔE/kT)
    - RMSD: Root Mean Square Deviation for structural similarity
    - Best practice: Select lowest-energy conformer for single-conformer storage

Usage:

    uv run python -m usearchmolecules.prep_conformers --datasets example
    uv run python -m usearchmolecules.prep_conformers --datasets example --optimizations 0
    uv run python -m usearchmolecules.prep_conformers --datasets example --conformers 20 --batch-size 2000
    pixi run python -m usearchmolecules.prep_conformers --datasets example --use-gpu

My defaults for benchmarking:

    pixi run python -m usearchmolecules.prep_conformers --datasets example --batch-size 100
    pixi run python -m usearchmolecules.prep_conformers --datasets example --batch-size 100 --use-gpu

With larger batches the H100 yields ~30 mols/s and ~300 conf/s (10 conformers, 200 MMFF iterations):

    pixi run python -m usearchmolecules.prep_conformers --datasets example --batch-size 2000
    pixi run python -m usearchmolecules.prep_conformers --datasets example --batch-size 2000 --use-gpu

Project: USearchMolecules
File: usearchmolecules/prep_conformers.py
Author: Ash Vardanian
Date: October 27, 2025
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numkong as nk
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from numpy.typing import NDArray
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdDistGeom, rdForceFieldHelpers, rdMolDescriptors
from tqdm import tqdm  # type: ignore[import-untyped]

from usearchmolecules.dataset import atomic_output, is_fingerprint_shard

# Optional GPU acceleration with nvMolKit
try:
    from nvmolkit import embedMolecules, mmffOptimization  # type: ignore[import-not-found,import-untyped]
    from nvmolkit.types import HardwareOptions  # type: ignore[import-not-found,import-untyped]

    NVMOLKIT_AVAILABLE = True
except ImportError:
    NVMOLKIT_AVAILABLE = False

logger = logging.getLogger(__name__)
DEFAULT_BATCH_SIZE = 1000


@dataclass
class ConformerStats:
    """Statistics for conformer generation profiling with throughput metrics."""

    molecules_processed: int = 0
    molecules_failed: int = 0
    conformers_generated: int = 0
    conformers_optimized: int = 0
    total_generation_time: float = 0.0
    total_optimization_time: float = 0.0
    total_export_time: float = 0.0
    min_energy: float = float("inf")
    max_energy: float = float("-inf")
    sum_energy: float = 0.0

    @property
    def success_rate(self) -> float:
        """Percentage of molecules successfully processed."""
        total = self.molecules_processed + self.molecules_failed
        return 100.0 * self.molecules_processed / total if total > 0 else 0.0

    @property
    def molecules_per_second(self) -> float:
        """Throughput: molecules processed per second."""
        total_time = self.total_generation_time + self.total_optimization_time
        return self.molecules_processed / total_time if total_time > 0 else 0.0

    @property
    def conformers_per_second(self) -> float:
        """Throughput: conformers generated per second."""
        return self.conformers_generated / self.total_generation_time if self.total_generation_time > 0 else 0.0

    @property
    def avg_generation_time(self) -> float:
        """Average time to generate conformers per molecule (seconds)."""
        return self.total_generation_time / self.molecules_processed if self.molecules_processed > 0 else 0.0

    @property
    def avg_optimization_time(self) -> float:
        """Average time to optimize conformers per molecule (seconds)."""
        return self.total_optimization_time / self.molecules_processed if self.molecules_processed > 0 else 0.0

    @property
    def avg_energy(self) -> float:
        """Average MMFF94 energy across all conformers (kcal/mol)."""
        return self.sum_energy / self.molecules_processed if self.molecules_processed > 0 else 0.0

    def accumulate(self, batch: ConformerStats) -> None:
        """Combine counts, timings, and energy bounds from a batch."""
        self.molecules_processed += batch.molecules_processed
        self.molecules_failed += batch.molecules_failed
        self.conformers_generated += batch.conformers_generated
        self.conformers_optimized += batch.conformers_optimized
        self.total_generation_time += batch.total_generation_time
        self.total_optimization_time += batch.total_optimization_time
        self.total_export_time += batch.total_export_time
        self.min_energy = min(self.min_energy, batch.min_energy)
        self.max_energy = max(self.max_energy, batch.max_energy)
        self.sum_energy += batch.sum_energy

    def to_dict(self) -> dict[str, int | float]:
        """Convert stats to dictionary for JSON export."""
        return {
            **asdict(self),
            "success_rate": self.success_rate,
            "molecules_per_second": self.molecules_per_second,
            "conformers_per_second": self.conformers_per_second,
            "avg_generation_time": self.avg_generation_time,
            "avg_optimization_time": self.avg_optimization_time,
            "avg_energy": self.avg_energy,
        }


def generate_conformer_etkdg(
    mol: Chem.Mol,
    num_conformers: int = 10,
    random_seed: int = 42,
    use_random_coords: bool = False,
) -> tuple[Chem.Mol, list[int]]:
    """Generate conformers using ETKDGv3 (Experimental Torsion-angle Knowledge Distance Geometry).

    ETKDGv3 is the default since RDKit 2024.03 and uses torsion angle preferences
    from the Cambridge Structural Database to generate high-quality conformers
    without requiring subsequent energy minimization.

    Args:
        mol: RDKit molecule object
        num_conformers: Number of conformers to generate
        random_seed: Random seed for reproducibility
        use_random_coords: Use random coordinates instead of ETKDG (faster but lower quality)

    Returns:
        Tuple of (molecule with hydrogens and conformers, list of conformer IDs)
    """
    # Add hydrogens if not present (returns new molecule)
    mol = Chem.AddHs(mol)

    params = rdDistGeom.ETKDGv3()
    params.randomSeed = random_seed  # type: ignore[assignment]
    params.numThreads = 0  # type: ignore[assignment]
    params.useRandomCoords = use_random_coords  # type: ignore[assignment]

    conformer_ids = rdDistGeom.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params)
    return mol, list(conformer_ids)


def optimize_conformer_mmff(
    mol: Chem.Mol,
    conformer_id: int = -1,
    max_iters: int = 200,
) -> tuple[bool, float]:
    """Optimize a single conformer using MMFF94 force field.

    Args:
        mol: RDKit molecule with conformers
        conformer_id: Conformer ID to optimize (-1 for all conformers)
        max_iters: Maximum number of optimization iterations

    Returns:
        Tuple of (converged: bool, energy: float in kcal/mol)
    """
    # Set up MMFF94 force field
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    if props is None:
        # Expected for organometallics and exotic molecules - tracked in stats
        logger.debug("Could not get MMFF properties for molecule")
        return False, float("inf")

    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props, confId=conformer_id)
    if ff is None:
        logger.debug(f"Could not create force field for conformer {conformer_id}")
        return False, float("inf")

    # Optimize
    converged = ff.Minimize(maxIts=max_iters)
    energy = ff.CalcEnergy()

    return converged == 0, energy


def optimize_all_conformers_mmff(
    mol: Chem.Mol,
    max_iters: int = 200,
) -> list[tuple[int, bool, float]]:
    """Optimize all conformers and return their energies.

    Args:
        mol: RDKit molecule with conformers
        max_iters: Maximum optimization iterations per conformer

    Returns:
        List of (conformer_id, converged, energy) tuples sorted by energy
    """
    results = []
    for conformer_id in range(mol.GetNumConformers()):
        converged, energy = optimize_conformer_mmff(mol, conformer_id, max_iters)
        results.append((conformer_id, converged, energy))

    # Sort by energy (lowest first)
    results.sort(key=lambda x: x[2])
    return results


def select_lowest_energy_conformer(mol: Chem.Mol, energies: list[tuple[int, bool, float]]) -> int:
    """Select the conformer with the lowest MMFF94 energy.

    Best practice: The lowest energy conformer is most likely to represent
    the bioactive conformation for drug discovery applications.

    Args:
        mol: RDKit molecule with conformers
        energies: List of (conformer_id, converged, energy) tuples

    Returns:
        Conformer ID with lowest energy
    """
    if not energies:
        return 0
    return energies[0][0]  # Already sorted by energy


def compute_boltzmann_weights(
    energies: list[float],
    temperature: float = 298.15,
) -> NDArray[np.float64]:
    """Calculate Boltzmann population weights for conformers.

    Boltzmann weighting reflects the thermodynamic population of conformers
    at a given temperature. Lower energy conformers have higher populations.

    Formula: w_i = exp(-E_i/kT) / Σ exp(-E_j/kT)

    Args:
        energies: List of conformer energies in kcal/mol
        temperature: Temperature in Kelvin (default: 298.15 K = 25°C)

    Returns:
        Array of normalized Boltzmann weights summing to 1.0
    """
    gas_constant = 0.001987204  # kcal/(mol·K)
    values = np.asarray(energies, dtype=np.float64)

    # Shift energies relative to minimum to avoid numerical overflow
    delta_energies = values - values.min()

    # Calculate Boltzmann factors, then normalize to weights summing to 1.0
    factors: NDArray[np.float64] = np.exp(-delta_energies / (gas_constant * temperature))
    factors /= factors.sum()
    return factors


def conformer_to_molblock(mol: Chem.Mol, conformer_id: int = -1) -> bytes:
    """Serialize conformer to mol block for Parquet storage.

    Args:
        mol: RDKit molecule with conformers
        conformer_id: Conformer ID to serialize (-1 for default)

    Returns:
        Mol block as bytes
    """
    mol_block = Chem.MolToMolBlock(mol, confId=conformer_id)
    return mol_block.encode("utf-8")


def compute_rmsd(mol: Chem.Mol, conformer_id_first: int, conformer_id_second: int) -> float:
    """Calculate the RMSD between two conformers of the same molecule.

    NumKong superposes the coordinates by rotation and translation while preserving atom correspondence.

    Args:
        mol: RDKit molecule containing both conformers.
        conformer_id_first: RDKit ID of the first conformer.
        conformer_id_second: RDKit ID of the second conformer.

    Returns:
        RMSD in angstroms.
    """
    packed = nk.shapes_pack(
        [
            mol.GetConformer(conformer_id_first).GetPositions(),
            mol.GetConformer(conformer_id_second).GetPositions(),
        ]
    )
    return float(np.asarray(nk.rmsds_packed(packed[0], packed[1]))[0, 0])


def remove_duplicate_conformers(
    mol: Chem.Mol,
    energies: list[tuple[int, bool, float]],
    rmsd_threshold: float = 0.5,
    *,
    out: NDArray[np.float64] | None = None,
) -> list[tuple[int, bool, float]]:
    """Remove conformers closer than the threshold after superposition.

    NumKong packs each conformer's coordinates once and computes the pairwise RMSDs.
    Each candidate is compared with the conformers already kept.

    Args:
        mol: RDKit molecule containing the conformers.
        energies: `(conformer_id, converged, energy)` tuples in priority order.
            Sort by ascending energy to prefer lower-energy conformers.
        rmsd_threshold: RMSD cutoff for duplicates, in angstroms.
        out: Optional writable, C-contiguous, one-dimensional float64 scratch buffer
            with at least `len(energies) ** 2` elements.

    Returns:
        The retained entries in their original order.
    """
    if len(energies) <= 1:
        return energies

    points = [mol.GetConformer(conformer_id).GetPositions() for conformer_id, _, _ in energies]
    packed = nk.shapes_pack(points, dtype="f32")
    count = len(energies)
    rmsds = np.empty((count, count), dtype=np.float64) if out is None else out[: count * count].reshape(count, count)
    nk.rmsds_packed(packed, packed, out=rmsds)
    kept: list[int] = []
    for row in range(len(energies)):
        if not any(rmsds[row, previous] < rmsd_threshold for previous in kept):
            kept.append(row)
    return [energies[row] for row in kept]


def process_batch_to_conformers_gpu(
    smiles_list: list[str],
    num_conformers: int = 10,
    optimization_iters: int = 200,
    remove_duplicates: bool = True,
    rmsd_threshold: float = 0.5,
    random_seed: int = 42,
) -> tuple[list[bytes | None], list[float], ConformerStats]:
    """Process a batch of SMILES strings using GPU-accelerated nvMolKit.

    Uses nvMolKit's batch processing for GPU-accelerated conformer generation and optimization.
    Significantly faster than CPU for large batches.

    GPU Memory Requirements:
        - Small molecules (~10 heavy atoms): ~1-2 MB per conformer
        - Medium molecules (~25 heavy atoms): ~5-10 MB per conformer
        - Large molecules (~50 heavy atoms): ~20-30 MB per conformer
        - Rule of thumb: batch_size × num_conformers × 10 MB < GPU_memory
        - Example: 50 molecules × 100 conformers = 5000 conformers ≈ 50 GB

    Args:
        smiles_list: List of SMILES strings to process
        num_conformers: Number of conformers to generate per molecule
        optimization_iters: MMFF optimization iterations (0 to skip)
        remove_duplicates: Retained for callers; the best conformer always survives deduplication
        rmsd_threshold: Retained for callers of the best-conformer path
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (mol_blocks, energies, stats)
        - mol_blocks: List of byte strings, one per input SMILES (None for failures)
        - energies: List of floats, one per input SMILES (inf for failures)
        - stats: Performance statistics

    Raises:
        RuntimeError: If nvMolKit is not available or GPU runs out of memory
    """
    if not NVMOLKIT_AVAILABLE:
        raise RuntimeError("nvMolKit is not available. Install it to use GPU acceleration.")

    stats = ConformerStats()
    generation_start = time.time()

    # Pre-allocate output arrays with correct length
    batch_size = len(smiles_list)
    mol_blocks: list[bytes | None] = [None] * batch_size
    energies_list: list[float] = [float("inf")] * batch_size

    # Parse SMILES and prepare molecules for GPU processing
    molecules = []
    molecule_to_batch_index = []  # Maps molecules list index → smiles_list index

    for idx, smiles in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                stats.molecules_failed += 1
                continue

            mol = Chem.AddHs(mol)
            molecules.append(mol)
            molecule_to_batch_index.append(idx)
        except Exception:
            stats.molecules_failed += 1

    if not molecules:
        stats.total_generation_time = time.time() - generation_start
        assert len(mol_blocks) == batch_size, f"Output size mismatch: {len(mol_blocks)} != {batch_size}"
        assert len(energies_list) == batch_size, f"Energy size mismatch: {len(energies_list)} != {batch_size}"
        return mol_blocks, energies_list, stats

    # Configure GPU hardware options for optimal performance
    hardware_opts = HardwareOptions(
        preprocessingThreads=-1,  # Auto-detect CPU threads
        batchSize=-1,  # Auto-tune batch size for GPU
        batchesPerGpu=-1,  # Auto-tune concurrent batches
        gpuIds=[],  # Use all available GPUs
    )

    # Set up ETKDG parameters for nvMolKit
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = random_seed  # type: ignore[assignment]
    params.useRandomCoords = True  # type: ignore[assignment]

    # Generate conformers on GPU with proper error handling
    try:
        embedMolecules.EmbedMolecules(
            molecules,
            params,
            confsPerMolecule=num_conformers,
            maxIterations=-1,
            hardwareOptions=hardware_opts,
        )
    except RuntimeError as e:
        error_msg = str(e)
        if "out of memory" in error_msg.lower() or "cuda" in error_msg.lower():
            total_conformers = len(molecules) * num_conformers
            raise RuntimeError(
                f"GPU out of memory: batch_size={len(molecules)}, conformers={num_conformers}, "
                f"total={total_conformers}. Reduce --batch-size or --conformers."
            ) from e
        raise

    # Count generated conformers
    for mol in molecules:
        stats.conformers_generated += mol.GetNumConformers()

    # Optimize conformers on GPU if requested and capture energies
    # Pre-filter molecules to avoid nvMolKit crashes on MMFF-incompatible molecules
    mol_energies_list: list[list[float]] = [[] for _ in molecules]  # Initialize with empty lists
    if optimization_iters > 0:
        # Pre-check each molecule for MMFF compatibility (same check nvMolKit does internally)
        valid_indices = []
        valid_molecules = []
        invalid_indices = []

        for idx, mol in enumerate(molecules):
            props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
            if props is not None:
                valid_indices.append(idx)
                valid_molecules.append(mol)
            else:
                invalid_indices.append(idx)
                logger.debug(f"Molecule {idx} in batch cannot be MMFF optimized (organometallic/exotic atoms)")

        # Log MMFF filtering stats
        if invalid_indices:
            logger.info(
                f"Pre-filtered batch: {len(valid_molecules)}/{len(molecules)} molecules MMFF-compatible, "
                f"{len(invalid_indices)} will use ETKDG conformers with energy=0.0"
            )

        # Only optimize MMFF-compatible molecules on GPU
        if valid_molecules:
            try:
                # nvMolKit returns list[list[float]] - energies for each valid molecule's conformers
                valid_energies = mmffOptimization.MMFFOptimizeMoleculesConfs(
                    valid_molecules, maxIters=optimization_iters, hardwareOptions=hardware_opts
                )
                # Map results back to original molecule indices
                for valid_index, original_index in enumerate(valid_indices):
                    mol_energies_list[original_index] = valid_energies[valid_index]

                stats.conformers_optimized += sum(len(e) for e in valid_energies)
            except RuntimeError as e:
                error_msg = str(e)
                if "out of memory" in error_msg.lower():
                    total_conformers = len(valid_molecules) * num_conformers
                    raise RuntimeError(
                        f"GPU OOM during optimization: batch_size={len(valid_molecules)}, "
                        f"conformers={num_conformers}, total={total_conformers}. "
                        f"Reduce --batch-size or --conformers."
                    ) from e
                raise

    # Process results for each molecule
    for molecule_index, mol in enumerate(molecules):
        batch_index = molecule_to_batch_index[molecule_index]

        try:
            if mol.GetNumConformers() == 0:
                stats.molecules_failed += 1
                continue

            # Get energies from nvMolKit or set to 0 if no optimization
            # Note: mol_energies_list[molecule_index] will be empty for MMFF-incompatible molecules
            if optimization_iters > 0 and molecule_index < len(mol_energies_list) and mol_energies_list[molecule_index]:
                conformer_energies = mol_energies_list[molecule_index]
                # Build (conformer_id, converged, energy) tuples sorted by energy
                energies = [
                    (conformer_id, True, conformer_energies[conformer_id])
                    for conformer_id in range(min(len(conformer_energies), mol.GetNumConformers()))
                ]
                energies.sort(key=lambda x: x[2])
            else:
                # No optimization OR MMFF-incompatible - keep ETKDG conformer with energy=0
                energies = [(0, True, 0.0)]

            if not energies:
                stats.molecules_failed += 1
                continue

            best_conformer_id, _, best_energy = energies[0]

            # Serialize best conformer
            mol_block = conformer_to_molblock(mol, best_conformer_id)
            mol_blocks[batch_index] = mol_block
            energies_list[batch_index] = best_energy

            # Update stats
            stats.molecules_processed += 1
            stats.sum_energy += best_energy
            stats.min_energy = min(stats.min_energy, best_energy)
            stats.max_energy = max(stats.max_energy, best_energy)

        except Exception as e:
            logger.debug(f"Failed to process molecule at batch index {batch_index}: {e}")
            stats.molecules_failed += 1

    stats.total_generation_time = time.time() - generation_start

    # Validate output lengths match input
    assert len(mol_blocks) == batch_size, f"Output size mismatch: {len(mol_blocks)} != {batch_size}"
    assert len(energies_list) == batch_size, f"Energy size mismatch: {len(energies_list)} != {batch_size}"

    return mol_blocks, energies_list, stats


def process_batch_to_conformers(
    smiles_list: list[str],
    num_conformers: int = 10,
    optimization_iters: int = 200,
    remove_duplicates: bool = True,
    rmsd_threshold: float = 0.5,
    random_seed: int = 42,
) -> tuple[list[bytes | None], list[float], ConformerStats]:
    """Process a batch of SMILES strings to generate conformers efficiently (CPU).

    Processes molecules serially but RDKit internally uses multithreading for conformer generation.
    For batch_size=1000 and num_conformers=50, generates up to 50,000 conformers
    which are then filtered and regrouped into 1000 outputs.

    Args:
        smiles_list: List of SMILES strings to process
        num_conformers: Number of conformers to generate per molecule
        optimization_iters: MMFF optimization iterations (0 to skip)
        remove_duplicates: Retained for callers; the best conformer always survives deduplication
        rmsd_threshold: Retained for callers of the best-conformer path
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (mol_blocks, energies, stats)
        - mol_blocks: List of byte strings, one per input SMILES (None for failures)
        - energies: List of floats, one per input SMILES (inf for failures)
        - stats: Performance statistics
    """
    stats = ConformerStats()
    generation_start = time.time()

    # Pre-allocate output arrays with correct length
    batch_size = len(smiles_list)
    mol_blocks: list[bytes | None] = [None] * batch_size
    energies_list: list[float] = [float("inf")] * batch_size

    # Process molecules in batch (RDKit handles internal parallelism)
    for idx, smiles in enumerate(smiles_list):
        try:
            # Parse SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                stats.molecules_failed += 1
                continue

            # Generate conformers (returns molecule with hydrogens + conf IDs)
            mol, conformer_ids = generate_conformer_etkdg(mol, num_conformers, random_seed)

            if len(conformer_ids) == 0:
                stats.molecules_failed += 1
                continue

            stats.conformers_generated += len(conformer_ids)

            best_conformer_id = conformer_ids[0]
            best_energy = 0.0
            if optimization_iters > 0:
                energies = optimize_all_conformers_mmff(mol, optimization_iters)
                valid_energies = [e for e in energies if e[2] != float("inf")]
                if valid_energies:
                    stats.conformers_optimized += len(valid_energies)
                    best_conformer_id, _, best_energy = valid_energies[0]
                else:
                    logger.debug("MMFF optimization failed for %s, using the embedded conformer", smiles)

            # Serialize best conformer
            mol_block = conformer_to_molblock(mol, best_conformer_id)
            mol_blocks[idx] = mol_block
            energies_list[idx] = best_energy

            # Update stats
            stats.molecules_processed += 1
            stats.sum_energy += best_energy
            stats.min_energy = min(stats.min_energy, best_energy)
            stats.max_energy = max(stats.max_energy, best_energy)

        except Exception as e:
            logger.debug(f"Failed to process SMILES {smiles}: {e}")
            stats.molecules_failed += 1

    stats.total_generation_time = time.time() - generation_start

    # Validate output lengths match input
    assert len(mol_blocks) == batch_size, f"Output size mismatch: {len(mol_blocks)} != {batch_size}"
    assert len(energies_list) == batch_size, f"Energy size mismatch: {len(energies_list)} != {batch_size}"

    return mol_blocks, energies_list, stats


# region Shard Emission

# The schema SmallField writes, so a fallback shard is interchangeable with a generated one.
CONFORMER_SCHEMA = pa.schema(
    [
        pa.field("input_shard", pa.string(), nullable=False),
        pa.field("input_row", pa.uint64(), nullable=False),
        pa.field("smiles", pa.string(), nullable=False),
        pa.field("conformer_index", pa.uint8(), nullable=False),
        pa.field("status", pa.uint8(), nullable=False),
        pa.field("n_heavy_atoms", pa.uint16()),
        pa.field("n_atoms", pa.uint16()),
        pa.field("n_bonds", pa.uint16()),
        pa.field("molecular_weight", pa.float32()),
        pa.field("n_conformers", pa.uint8()),
        pa.field("conformer_coords", pa.list_(pa.float16())),
        pa.field("conformer_energy", pa.float32()),
        pa.field("usrcat", pa.list_(pa.float16())),
    ]
)

# `conformer_status_t`, kept in step with SmallField's append-only enum.
STATUS_SUCCESS = 0
STATUS_MMFF_UNCONVERGED = 2
STATUS_INVALID_SMILES = 3
STATUS_TOO_MANY_ATOMS = 4
MAX_ATOMS = 192


def molecule_to_conformer_rows(
    smiles: str,
    input_shard: str,
    input_row: int,
    num_conformers: int,
    optimization_iters: int,
    random_seed: int,
    *,
    rmsd_threshold: float | None = None,
    rmsd_out: NDArray[np.float64] | None = None,
) -> list[dict]:
    """Generate one molecule's conformers as rows in SmallField's schema.

    A refused molecule keeps a single row carrying its status and null geometry, which is the shape
    the generated shards use and what `validate_shard.py` checks for.
    """

    def refusal(status: int) -> list[dict]:
        return [
            {
                "input_shard": input_shard,
                "input_row": input_row,
                "smiles": smiles,
                "conformer_index": 0,
                "status": status,
                "n_heavy_atoms": None,
                "n_atoms": None,
                "n_bonds": None,
                "molecular_weight": None,
                "n_conformers": None,
                "conformer_coords": None,
                "conformer_energy": None,
                "usrcat": None,
            }
        ]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return refusal(STATUS_INVALID_SMILES)
    if mol.GetNumAtoms() > MAX_ATOMS:
        return refusal(STATUS_TOO_MANY_ATOMS)

    try:
        mol_h, conformer_ids = generate_conformer_etkdg(mol, num_conformers, random_seed)
        if not conformer_ids:
            return refusal(STATUS_MMFF_UNCONVERGED)
        energies = (
            optimize_all_conformers_mmff(mol_h, optimization_iters)
            if optimization_iters
            else [(cid, True, 0.0) for cid in conformer_ids]
        )
    except Exception:
        return refusal(STATUS_MMFF_UNCONVERGED)

    usable = [entry for entry in energies if np.isfinite(entry[2])][:num_conformers]
    if not usable:
        return refusal(STATUS_MMFF_UNCONVERGED)

    if rmsd_threshold is not None:
        usable = remove_duplicate_conformers(mol_h, usable, rmsd_threshold, out=rmsd_out)

    heavy = mol.GetNumAtoms()
    atoms = mol_h.GetNumAtoms()
    bonds = mol_h.GetNumBonds()
    weight = float(Descriptors.MolWt(mol_h))  # type: ignore[attr-defined]
    rows = []
    for rank, (conformer_id, _, energy) in enumerate(usable):
        positions = mol_h.GetConformer(conformer_id).GetPositions()
        positions = positions - positions.mean(axis=0)
        try:
            shape = list(rdMolDescriptors.GetUSRCAT(mol_h, confId=conformer_id))
        except Exception:
            shape = None
        rows.append(
            {
                "input_shard": input_shard,
                "input_row": input_row,
                "smiles": smiles,
                "conformer_index": rank,
                "status": STATUS_SUCCESS,
                "n_heavy_atoms": heavy,
                "n_atoms": atoms,
                "n_bonds": bonds,
                "molecular_weight": weight,
                "n_conformers": len(usable),
                "conformer_coords": positions.astype(np.float16).ravel().tolist(),
                "conformer_energy": float(energy),
                "usrcat": None if shape is None else np.asarray(shape, dtype=np.float16).tolist(),
            }
        )
    return rows


def write_conformer_shard(
    parquet_path: str | os.PathLike[str],
    num_conformers: int = 3,
    optimization_iters: int = 200,
    random_seed: int = 42,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    remove_duplicates: bool = False,
    rmsd_threshold: float = 0.5,
    progress: bool = False,
) -> int:
    """Write `<stem>.3D.parquet` beside the source shard in SmallField's staging schema.

    The output contains multiple conformer rows per molecule.
    Returns the number of conformer rows written, or zero if the file was already generated.
    """
    parquet_path = Path(parquet_path)
    stem = parquet_path.stem
    destination = parquet_path.with_name(f"{stem}.3D.parquet")
    marker = destination.with_suffix(".parquet.encoded")
    if destination.is_file():
        if not pq.read_schema(destination).equals(CONFORMER_SCHEMA):
            raise FileExistsError(f"{destination} already contains a different conformer schema")
        if marker.is_file():
            logger.info("Skipping %s: already generated", stem)
            return 0

    threshold = rmsd_threshold if remove_duplicates else None
    rmsd_out = np.empty(num_conformers**2, dtype=np.float64) if remove_duplicates else None
    written = input_row = 0
    with (
        atomic_output(destination) as temporary,
        pq.ParquetFile(parquet_path) as source,
        pq.ParquetWriter(temporary, CONFORMER_SCHEMA, compression="snappy") as writer,
        tqdm(total=source.metadata.num_rows, desc=stem, unit="mol", disable=not progress) as status,
    ):
        for batch in source.iter_batches(batch_size=batch_size, columns=["smiles"]):
            rows = [
                conformer
                for row, smiles in enumerate(batch.column(0).to_pylist(), start=input_row)
                for conformer in molecule_to_conformer_rows(
                    smiles,
                    stem,
                    row,
                    num_conformers,
                    optimization_iters,
                    random_seed,
                    rmsd_threshold=threshold,
                    rmsd_out=rmsd_out,
                )
            ]
            writer.write_table(pa.Table.from_pylist(rows, schema=CONFORMER_SCHEMA))
            written += len(rows)
            input_row += batch.num_rows
            status.update(batch.num_rows)
    with atomic_output(marker) as temporary:
        temporary.write_text("ok\n", encoding="utf-8")
    logger.info("Wrote %s conformer rows to %s", written, destination)
    return written


# endregion Shard Emission


def augment_parquet_with_conformers(
    parquet_path: str | os.PathLike[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_conformers: int = 10,
    optimization_iters: int = 200,
    remove_duplicates: bool = True,
    rmsd_threshold: float = 0.5,
    use_gpu: bool = False,
    *,
    progress: bool = False,
) -> ConformerStats:
    """Add the lowest-energy conformer of each molecule to its fingerprint shard.

    Rewrite the shard in batches and replace it once the new Parquet file is complete.
    The output stores a mol block and its energy on each fingerprint row.

    Args:
        parquet_path: Fingerprint shard to update.
        batch_size: Maximum number of molecules to process at once.
        num_conformers: Number of conformers to attempt per molecule.
        optimization_iters: Maximum MMFF optimization iterations, or zero to skip.
        remove_duplicates: Compatibility parameter for callers of the best-conformer path.
        rmsd_threshold: Compatibility parameter for callers of the best-conformer path.
        use_gpu: Use nvMolKit to embed and optimize the conformers.
        progress: Display progress while processing the shard.

    Returns:
        Statistics for the molecules and conformers processed.
    """
    original = pq.read_schema(parquet_path)
    fields = {
        "conformer_3d": pa.field("conformer_3d", pa.binary()),
        "conformer_energy": pa.field("conformer_energy", pa.float64()),
    }
    missing = [field for name, field in fields.items() if name not in original.names]
    if not missing:
        logger.info("Skipping %s: already has conformers", parquet_path)
        return ConformerStats()

    existing = [fields.get(field.name, field) for field in original]
    schema = pa.schema([*existing, *missing], metadata=original.metadata)
    column_names = schema.names

    process = process_batch_to_conformers_gpu if use_gpu else process_batch_to_conformers
    total_stats = ConformerStats()
    overall_start = time.perf_counter()
    with (
        atomic_output(parquet_path) as temporary,
        pq.ParquetFile(parquet_path) as source,
        pq.ParquetWriter(temporary, schema) as writer,
        tqdm(total=source.metadata.num_rows, desc="Generating conformers", unit="mol", disable=not progress) as status,
    ):
        for batch in source.iter_batches(batch_size=batch_size):
            smiles = batch.column("smiles").to_pylist()
            mol_blocks, energies, stats = process(
                smiles,
                num_conformers=num_conformers,
                optimization_iters=optimization_iters,
                remove_duplicates=remove_duplicates,
                rmsd_threshold=rmsd_threshold,
            )
            conformers = {
                "conformer_3d": pa.array(
                    (block if block is not None else b"" for block in mol_blocks), type=pa.binary()
                ),
                "conformer_energy": pa.array(energies, type=pa.float64()),
            }
            columns = [
                conformers[name] if name in conformers else batch.column(index)
                for index, name in enumerate(column_names)
            ]
            writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))
            total_stats.accumulate(stats)
            status.update(batch.num_rows)
            elapsed = time.perf_counter() - overall_start
            if progress and elapsed > 0:
                status.set_postfix(
                    {
                        "mol/s": f"{status.n / elapsed:.1f}",
                        "conf/s": f"{total_stats.conformers_generated / elapsed:.0f}",
                        "failed": total_stats.molecules_failed,
                    }
                )
    return total_stats


main_epilog = """
Examples:
  # Generate conformers with defaults (10 ETKDG samples, 200 MMFF iterations)
  uv run python -m usearchmolecules.prep_conformers --datasets example

  # Skip MMFF optimization (ETKDG-only, faster but less accurate)
  uv run python -m usearchmolecules.prep_conformers --datasets example --optimizations 0

  # Large batch processing for efficiency
  uv run python -m usearchmolecules.prep_conformers --datasets example --batch-size 2000

  # Write multiple conformers with RMSD deduplication
  uv run python -m usearchmolecules.prep_conformers --datasets example --staging --remove-duplicates 1

  # GPU acceleration
  uv run python -m usearchmolecules.prep_conformers --datasets example --use-gpu
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Generate 3D conformers with ETKDG and MMFF94 (batch processing)",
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
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of molecules to process in each batch (default: 1000)",
    )
    parser.add_argument(
        "--conformers",
        type=int,
        default=10,
        help="Number of conformers to generate per molecule (default: 10)",
    )
    parser.add_argument(
        "--optimizations",
        type=int,
        default=200,
        help="MMFF optimization iterations per conformer, 0 to skip (default: 200)",
    )
    parser.add_argument(
        "--remove-duplicates",
        type=int,
        choices=[0, 1],
        default=0,
        help="Deduplicate conformers written by --staging by RMSD: 1=yes, 0=no (default: 0)",
    )
    parser.add_argument(
        "--rmsd-threshold",
        type=float,
        default=0.5,
        help="RMSD threshold in Angstroms for duplicate detection (default: 0.5)",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Use nvMolKit GPU acceleration (requires CUDA, nvMolKit)",
    )

    parser.add_argument(
        "--staging",
        action="store_true",
        help="Write a separate 3D Parquet shard in SmallField's row-per-conformer schema",
    )

    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.conformers < 1 or args.optimizations < 0:
        parser.error("batch size and conformer count must be positive, and optimizations must be nonnegative")
    if not np.isfinite(args.rmsd_threshold) or args.rmsd_threshold < 0:
        parser.error("--rmsd-threshold must be finite and nonnegative")
    if args.use_gpu and not NVMOLKIT_AVAILABLE:
        parser.error("--use-gpu requires nvMolKit and CUDA")
    if args.use_gpu and args.staging:
        parser.error("--staging uses the CPU conformer producer")
    if args.staging and args.conformers > 255:
        parser.error("--staging supports at most 255 conformers per molecule")

    rdBase.DisableLog("rdApp.*")
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    for dataset in args.datasets:
        directory = Path("data") / dataset / "parquet"
        if not directory.is_dir():
            logger.warning("Skipping %s: directory %s is missing", dataset, directory)
            continue

        paths = sorted(path for path in directory.iterdir() if is_fingerprint_shard(path.name))
        if args.staging:
            for path in paths:
                write_conformer_shard(
                    path,
                    batch_size=args.batch_size,
                    num_conformers=args.conformers,
                    optimization_iters=args.optimizations,
                    remove_duplicates=bool(args.remove_duplicates),
                    rmsd_threshold=args.rmsd_threshold,
                    progress=True,
                )
            continue

        dataset_stats = ConformerStats()
        for path in paths:
            stats = augment_parquet_with_conformers(
                path,
                batch_size=args.batch_size,
                num_conformers=args.conformers,
                optimization_iters=args.optimizations,
                use_gpu=args.use_gpu,
                progress=True,
            )
            dataset_stats.accumulate(stats)
        logger.info(
            "%s: processed %s molecules, %s failures",
            dataset,
            dataset_stats.molecules_processed,
            dataset_stats.molecules_failed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
