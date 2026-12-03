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
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from usearchmolecules.dataset import is_fingerprint_shard

try:
    import numkong as nk
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
except ImportError:
    print("Error: RDKit and NumKong are required for conformer generation")
    print("Install with: uv pip install 'usearch-molecules[dev]'")
    sys.exit(1)

# Optional GPU acceleration with nvMolKit
try:
    from nvmolkit import embedMolecules, mmffOptimization
    from nvmolkit.types import HardwareOptions

    NVMOLKIT_AVAILABLE = True
except ImportError:
    NVMOLKIT_AVAILABLE = False

# Suppress RDKit warnings about unusual atom types, charges, etc.
# These are expected for organometallics and exotic molecules in large databases
RDLogger.DisableLog("rdApp.*")

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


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

    def to_dict(self) -> dict:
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

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.numThreads = 0  # Use all available threads
    params.useRandomCoords = use_random_coords

    conformer_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params)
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
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        # Expected for organometallics and exotic molecules - tracked in stats
        logger.debug("Could not get MMFF properties for molecule")
        return False, float("inf")

    ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=conformer_id)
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
) -> np.ndarray:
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
    R = 0.001987204  # Gas constant in kcal/(mol·K)
    energies = np.array(energies)

    # Shift energies relative to minimum to avoid numerical overflow
    min_energy = np.min(energies)
    delta_energies = energies - min_energy

    # Calculate Boltzmann factors, then normalize to weights summing to 1.0
    boltzmann_factors = np.exp(-delta_energies / (R * temperature))
    return boltzmann_factors / np.sum(boltzmann_factors)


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
) -> list[tuple[int, bool, float]]:
    """Remove conformers closer than the threshold after superposition.

    NumKong packs each conformer's coordinates once and computes the pairwise RMSDs.
    Each candidate is compared with the conformers already kept.

    Args:
        mol: RDKit molecule containing the conformers.
        energies: `(conformer_id, converged, energy)` tuples in priority order.
            Sort by ascending energy to prefer lower-energy conformers.
        rmsd_threshold: RMSD cutoff for duplicates, in angstroms.

    Returns:
        The retained entries in their original order.
    """
    if len(energies) <= 1:
        return energies

    points = [mol.GetConformer(conformer_id).GetPositions() for conformer_id, _, _ in energies]
    packed = nk.shapes_pack(points, dtype="f32")
    rmsds = np.asarray(nk.rmsds_packed(packed, packed))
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
        remove_duplicates: Remove duplicate conformers based on RMSD
        rmsd_threshold: RMSD threshold for duplicate detection (Angstroms)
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
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.useRandomCoords = True  # Required for nvMolKit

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
            props = AllChem.MMFFGetMoleculeProperties(mol)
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

            # Remove duplicates if requested (CPU-based, can be slow)
            if remove_duplicates and len(energies) > 1:
                energies = remove_duplicate_conformers(mol, energies, rmsd_threshold)

            # Select lowest energy conformer
            best_conformer_id = energies[0][0]
            best_energy = energies[0][2]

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
        remove_duplicates: Remove duplicate conformers based on RMSD
        rmsd_threshold: RMSD threshold for duplicate detection (Angstroms)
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

            # Optimize conformers if requested
            if optimization_iters > 0:
                energies = optimize_all_conformers_mmff(mol, optimization_iters)

                # Filter out conformers that failed MMFF (have infinite energy)
                valid_energies = [e for e in energies if e[2] != float("inf")]

                if valid_energies:
                    # Optimization succeeded for at least some conformers
                    stats.conformers_optimized += len(valid_energies)

                    # Remove duplicates if requested
                    if remove_duplicates and len(valid_energies) > 1:
                        valid_energies = remove_duplicate_conformers(mol, valid_energies, rmsd_threshold)

                    # Select lowest energy conformer
                    best_conformer_id = valid_energies[0][0]
                    best_energy = valid_energies[0][2]
                else:
                    # MMFF failed for all conformers - fall back to unoptimized
                    logger.debug(f"MMFF optimization failed for {smiles}, using unoptimized conformer")
                    best_conformer_id = conformer_ids[0]
                    best_energy = 0.0
            else:
                # No optimization - just pick first conformer
                best_conformer_id = conformer_ids[0]
                best_energy = 0.0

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
CONFORMER_SCHEMA = pa.schema([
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
])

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
) -> list[dict]:
    """Generate one molecule's conformers as rows in SmallField's schema.

    A refused molecule keeps a single row carrying its status and null geometry, which is the shape
    the generated shards use and what `validate_shard.py` checks for.
    """

    def refusal(status: int) -> list[dict]:
        return [{
            "input_shard": input_shard, "input_row": input_row, "smiles": smiles,
            "conformer_index": 0, "status": status, "n_heavy_atoms": None, "n_atoms": None,
            "n_bonds": None, "molecular_weight": None, "n_conformers": None,
            "conformer_coords": None, "conformer_energy": None, "usrcat": None,
        }]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return refusal(STATUS_INVALID_SMILES)
    if mol.GetNumAtoms() > MAX_ATOMS:
        return refusal(STATUS_TOO_MANY_ATOMS)

    try:
        mol_h, conformer_ids = generate_conformer_etkdg(mol, num_conformers, random_seed)
        if not conformer_ids:
            return refusal(STATUS_MMFF_UNCONVERGED)
        energies = optimize_all_conformers_mmff(mol_h, optimization_iters) if optimization_iters else [
            (cid, True, 0.0) for cid in conformer_ids
        ]
    except Exception:
        return refusal(STATUS_MMFF_UNCONVERGED)

    usable = [entry for entry in energies if np.isfinite(entry[2])][:num_conformers]
    if not usable:
        return refusal(STATUS_MMFF_UNCONVERGED)

    heavy = mol.GetNumAtoms()
    atoms = mol_h.GetNumAtoms()
    bonds = mol_h.GetNumBonds()
    weight = float(Descriptors.MolWt(mol_h))
    rows = []
    for rank, (conformer_id, _, energy) in enumerate(usable):
        positions = mol_h.GetConformer(conformer_id).GetPositions()
        positions = positions - positions.mean(axis=0)
        try:
            shape = list(rdMolDescriptors.GetUSRCAT(mol_h, confId=conformer_id))
        except Exception:
            shape = None
        rows.append({
            "input_shard": input_shard, "input_row": input_row, "smiles": smiles,
            "conformer_index": rank, "status": STATUS_SUCCESS, "n_heavy_atoms": heavy,
            "n_atoms": atoms, "n_bonds": bonds, "molecular_weight": weight,
            "n_conformers": len(usable),
            "conformer_coords": positions.astype(np.float16).ravel().tolist(),
            "conformer_energy": float(energy),
            "usrcat": None if shape is None else np.asarray(shape, dtype=np.float16).tolist(),
        })
    return rows


def write_conformer_shard(
    parquet_path: str,
    num_conformers: int = 3,
    optimization_iters: int = 200,
    random_seed: int = 42,
) -> int:
    """Write `<stem>.3D.parquet` beside a fingerprint shard, in SmallField's schema."""

    stem = os.path.basename(parquet_path).removesuffix(".parquet")
    destination = os.path.join(os.path.dirname(parquet_path), f"{stem}.3D.parquet")
    if os.path.exists(destination + ".encoded"):
        logger.info(f"Skipping {stem}: already generated")
        return 0

    smiles_rows = pq.read_table(parquet_path, columns=["smiles"])["smiles"].to_pylist()
    rows = []
    for input_row, smiles in enumerate(tqdm(smiles_rows, unit="mol", desc=stem)):
        rows.extend(molecule_to_conformer_rows(
            smiles, stem, input_row, num_conformers, optimization_iters, random_seed))

    pq.write_table(pa.Table.from_pylist(rows, schema=CONFORMER_SCHEMA), destination, compression="snappy")
    with open(destination + ".encoded", "w") as handle:
        handle.write("ok\n")
    logger.info(f"Wrote {destination}: {len(rows):,} conformer rows")
    return len(rows)


# endregion Shard Emission


def augment_parquet_with_conformers(
    parquet_path: str,
    batch_size: int = 1000,
    num_conformers: int = 10,
    optimization_iters: int = 200,
    remove_duplicates: bool = True,
    rmsd_threshold: float = 0.5,
    use_gpu: bool = False,
) -> ConformerStats:
    """Augment a single Parquet file with 3D conformers using batch processing.

    Processes molecules in batches for efficiency. With batch_size=1000 and
    num_conformers=50, RDKit generates up to 50,000 conformers per batch,
    which are filtered and regrouped into 1000 best conformers.

    Args:
        parquet_path: Path to Parquet file
        batch_size: Number of molecules to process in each batch
        num_conformers: Number of conformers to generate per molecule
        optimization_iters: MMFF optimization iterations (0 to skip)
        remove_duplicates: Remove duplicate conformers based on RMSD
        rmsd_threshold: RMSD threshold for duplicate detection (Angstroms)
        use_gpu: Use GPU-accelerated nvMolKit for conformer generation

    Returns:
        ConformerStats with performance metrics
    """
    # Check if already processed
    meta = pq.read_metadata(parquet_path)
    column_names = meta.schema.names
    if "conformer_3d" in column_names and "conformer_energy" in column_names:
        logger.info(f"Skipping {parquet_path}: already has conformers")
        return ConformerStats()

    logger.info(f"Processing {parquet_path}")
    table = pq.read_table(parquet_path)
    smiles_array = table["smiles"].to_pylist()

    conformer_3d_list = []
    conformer_energy_list = []
    total_stats = ConformerStats()

    # Track timing for throughput calculation
    overall_start = time.time()
    total_conformers_generated = 0
    molecules_processed = 0

    # Process in batches
    num_batches = (len(smiles_array) + batch_size - 1) // batch_size

    pbar = tqdm(
        total=len(smiles_array),
        desc="Generating conformers",
        unit=" mol",
        postfix={"mol/s": 0, "conf/s": 0, "failed": 0},
    )

    for batch_index in range(num_batches):
        start_index = batch_index * batch_size
        end_index = min((batch_index + 1) * batch_size, len(smiles_array))
        batch_smiles = [str(s) for s in smiles_array[start_index:end_index]]

        # Process entire batch (GPU or CPU)
        process_fn = process_batch_to_conformers_gpu if use_gpu else process_batch_to_conformers
        mol_blocks, energies, batch_stats = process_fn(
            batch_smiles,
            num_conformers=num_conformers,
            optimization_iters=optimization_iters,
            remove_duplicates=remove_duplicates,
            rmsd_threshold=rmsd_threshold,
        )

        # Accumulate results
        for mol_block, energy in zip(mol_blocks, energies, strict=True):
            if mol_block is None:
                conformer_3d_list.append(b"")
                conformer_energy_list.append(float("inf"))
            else:
                conformer_3d_list.append(mol_block)
                conformer_energy_list.append(energy)

        # Update stats
        total_stats.molecules_processed += batch_stats.molecules_processed
        total_stats.molecules_failed += batch_stats.molecules_failed
        total_stats.conformers_generated += batch_stats.conformers_generated
        total_stats.conformers_optimized += batch_stats.conformers_optimized
        total_stats.total_generation_time += batch_stats.total_generation_time
        total_stats.sum_energy += batch_stats.sum_energy
        total_stats.min_energy = min(total_stats.min_energy, batch_stats.min_energy)
        total_stats.max_energy = max(total_stats.max_energy, batch_stats.max_energy)

        molecules_processed += len(batch_smiles)
        total_conformers_generated += batch_stats.conformers_generated

        # Update progress bar
        pbar.update(len(batch_smiles))
        elapsed = time.time() - overall_start
        if elapsed > 0:
            pbar.set_postfix(
                {
                    "mol/s": f"{molecules_processed / elapsed:.1f}",
                    "conf/s": f"{total_conformers_generated / elapsed:.0f}",
                    "failed": total_stats.molecules_failed,
                }
            )

    pbar.close()

    # Add columns to table
    conformer_3d_array = pa.array([bytes(x) for x in conformer_3d_list], pa.binary())
    conformer_energy_array = pa.array(conformer_energy_list, pa.float64())

    conformer_3d_field = pa.field("conformer_3d", pa.binary(), nullable=True)
    conformer_energy_field = pa.field("conformer_energy", pa.float64(), nullable=True)

    table = table.append_column(conformer_3d_field, conformer_3d_array)
    table = table.append_column(conformer_energy_field, conformer_energy_array)

    # Write back to Parquet
    pq.write_table(table, parquet_path)

    return total_stats


main_epilog = """
Examples:
  # Generate conformers with defaults (10 ETKDG samples, 200 MMFF iterations)
  uv run python -m usearchmolecules.prep_conformers --datasets example

  # Skip MMFF optimization (ETKDG-only, faster but less accurate)
  uv run python -m usearchmolecules.prep_conformers --datasets example --optimizations 0

  # Large batch processing for efficiency
  uv run python -m usearchmolecules.prep_conformers --datasets example --batch-size 2000

  # Enable RMSD deduplication (disabled by default for performance)
  uv run python -m usearchmolecules.prep_conformers --datasets example --remove-duplicates 1

  # GPU acceleration
  uv run python -m usearchmolecules.prep_conformers --datasets example --use-gpu
"""


def main():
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
        default=1000,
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
        help="Remove duplicate conformers based on RMSD: 1=yes, 0=no (default: 0 for performance)",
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

    args = parser.parse_args()

    # Check for GPU/CUDA availability
    if args.use_gpu:
        if not NVMOLKIT_AVAILABLE:
            logger.warning("GPU requested but nvMolKit not installed, falling back to CPU")
            args.use_gpu = False
        else:
            # Try to create a HardwareOptions object to verify CUDA works
            try:
                _ = HardwareOptions()
                logger.info("GPU acceleration enabled with nvMolKit")
            except Exception as e:
                logger.warning(f"GPU requested but CUDA initialization failed: {e}, falling back to CPU")
                args.use_gpu = False

    logger.info("Generating 3D conformers with ETKDG and MMFF94")
    logger.info(
        f"Datasets: {', '.join(args.datasets)} | "
        f"Batch size: {args.batch_size} | "
        f"Conformers: {args.conformers} | "
        f"Optimizations: {args.optimizations} | "
        f"Remove duplicates: {args.remove_duplicates} | "
        f"RMSD threshold: {args.rmsd_threshold} Å | "
        f"GPU: {args.use_gpu}"
    )

    for dataset in args.datasets:
        parquet_dir = f"data/{dataset}/parquet"
        if not os.path.exists(parquet_dir):
            logger.warning(f"Skipping {dataset}: directory {parquet_dir} not found")
            continue

        logger.info("")
        logger.info(f"Processing dataset: {dataset}")

        filenames = sorted(f for f in os.listdir(parquet_dir) if is_fingerprint_shard(f))
        dataset_stats = ConformerStats()

        for filename in filenames:
            parquet_path = os.path.join(parquet_dir, filename)

            try:
                stats = augment_parquet_with_conformers(
                    parquet_path,
                    batch_size=args.batch_size,
                    num_conformers=args.conformers,
                    optimization_iters=args.optimizations,
                    remove_duplicates=bool(args.remove_duplicates),
                    rmsd_threshold=args.rmsd_threshold,
                    use_gpu=args.use_gpu,
                )

                # Accumulate stats
                dataset_stats.molecules_processed += stats.molecules_processed
                dataset_stats.molecules_failed += stats.molecules_failed
                dataset_stats.conformers_generated += stats.conformers_generated
                dataset_stats.conformers_optimized += stats.conformers_optimized
                dataset_stats.total_generation_time += stats.total_generation_time
                dataset_stats.total_optimization_time += stats.total_optimization_time
                dataset_stats.sum_energy += stats.sum_energy
                dataset_stats.min_energy = min(dataset_stats.min_energy, stats.min_energy)
                dataset_stats.max_energy = max(dataset_stats.max_energy, stats.max_energy)

            except Exception as e:
                logger.error(f"Failed to process {filename}: {e}", exc_info=True)
                raise

        logger.info(f"✓ Successfully processed {dataset}")

    logger.info("")
    logger.info("Completed!")


if __name__ == "__main__":
    main()
