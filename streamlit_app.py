"""Interactive web app for molecular similarity search with 3D visualization.

Search for similar molecules using SMILES notation and view results in an interactive
3D viewer. Uses USearch for fast approximate nearest neighbor search on molecular
fingerprints, with 3Dmol.js for WebGL-based molecular visualization.

Geometry comes from the dataset's own `*.3D.parquet` shards. When a stored
conformer is unavailable, the viewer embeds the molecule for the current search.

Run with:
    uv run streamlit run streamlit_app.py

Learn more:
- Shape search in USearchMolecules: https://www.unum.cloud/blog/search-billion-molecules-without-embeddings
- SMILES: https://en.wikipedia.org/wiki/Simplified_molecular-input_line-entry_system
- Streamlit: https://docs.streamlit.io
- 3Dmol.js: https://3dmol.csb.pitt.edu

Project: USearchMolecules
File: streamlit_app.py
Author: Ash Vardanian
Date: November 18, 2023
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from html import escape
from time import perf_counter
from typing import Literal, cast

import numkong as nk
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.Chem.MolStandardize import rdMolStandardize
from usearch import Arena, Executor

from usearchmolecules.dataset import Conformer, FingerprintedDataset
from usearchmolecules.to_fingerprint import packed_ecfp4

TILES = 4  # One query molecule and its three nearest neighbours
GRID_HEIGHT = 800  # Pixels; `components.html` cannot size its own iframe to the viewport


@dataclass(slots=True)
class RerankScratch:
    distances: NDArray[np.float32] | nk.Tensor
    workspace: NDArray[np.uint8]
    gpu: nk.Capability | None


@dataclass(frozen=True, slots=True)
class Tile:
    smiles: str
    molblock: str | None
    provenance: str
    score: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    backend: str
    seconds: float
    match_count: int
    reranked: bool
    tiles: tuple[Tile, ...]


@st.cache_resource
def get_dataset(directory: str) -> FingerprintedDataset:
    """Load and cache the molecular dataset with USearch index."""
    return FingerprintedDataset.open(directory)


@st.cache_resource
def get_fragment_chooser() -> rdMolStandardize.LargestFragmentChooser:
    """The pipeline's own fragment choice, so rebuilt molecules match the stored coordinates."""
    return rdMolStandardize.LargestFragmentChooser(preferOrganic=True)


def stored_molecule(molecule: Chem.Mol, coordinates: NDArray[np.float16]) -> Chem.Mol | None:
    """Rebuild the largest fragment with explicit hydrogens to match the stored atom order.

    Return `None` if the resulting atom count differs from the stored coordinate count.
    """
    if len(Chem.GetMolFrags(molecule)) > 1:
        molecule = get_fragment_chooser().choose(molecule)
        Chem.SanitizeMol(molecule)
    molecule = Chem.AddHs(molecule)
    if molecule.GetNumAtoms() != len(coordinates):
        return None

    conformer = Chem.Conformer(molecule.GetNumAtoms())
    conformer.SetPositions(np.asarray(coordinates, dtype=np.float64))
    molecule.AddConformer(conformer, assignId=True)
    return molecule


def embedded_molecule(molecule: Chem.Mol) -> Chem.Mol | None:
    """Generate a fresh conformer with ETKDG and relax it with MMFF94 when available."""
    molecule = Chem.AddHs(molecule)
    if rdDistGeom.EmbedMolecule(molecule) != 0:
        return None
    rdForceFieldHelpers.MMFFOptimizeMolecule(molecule, maxIters=200)
    return molecule


def geometry(molecule: Chem.Mol | None, stored: Conformer | None) -> tuple[Chem.Mol | None, str]:
    """Return a renderable molecule and the source of its coordinates."""
    if molecule is not None:
        if stored is not None:
            coordinates, energy = stored
            rebuilt = stored_molecule(molecule, coordinates)
            if rebuilt is not None:
                return rebuilt, f"MMFF94 relaxed · {energy:.1f} kcal/mol"
        embedded = embedded_molecule(molecule)
        if embedded is not None:
            return embedded, "ETKDG · embedded in this session"
    return None, "Geometry unavailable"


def heavy_atom_coordinates(molecule: Chem.Mol) -> NDArray[np.float16]:
    """Extract heavy-atom positions for direct shape comparison."""
    atoms = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]
    return np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float16)[atoms]


def chamfer_distances(
    query: NDArray[np.float16],
    clouds: list[NDArray[np.float16]],
    residency: Literal["ram", "vram"],
) -> list[float]:
    """Compare the query's heavy-atom cloud with each candidate cloud in input order.

    Reuses the session's output buffer and CPU workspace for the selected residency.
    """
    scratch_key = f"rerank_scratch_{residency}"
    scratch: RerankScratch | None = st.session_state.get(scratch_key)
    if scratch is None or scratch.distances.shape[0] < len(clouds):
        distances: NDArray[np.float32] | nk.Tensor
        if residency == "vram":
            if not nk.count_devices_metal():
                raise RuntimeError("This NumKong build has no available Apple Metal device")
            gpu = nk.capabilities_enabled_metal(0)
            distances = nk.zeros(len(clouds), dtype="float32").copy(capabilities=gpu)
        else:
            gpu = None
            distances = np.empty(len(clouds), dtype=np.float32)
        workspace = scratch.workspace if scratch is not None else np.empty(0, dtype=np.uint8)
        scratch = RerankScratch(distances, workspace, gpu)
        st.session_state[scratch_key] = scratch

    packed_query = nk.shapes_pack(query, dtype="f16")
    packed_candidates = nk.shapes_pack(tuple(clouds), dtype="f16", threads=0)
    # Slice before reshaping so the result has the exact row stride the kernel expects.
    out = scratch.distances[: len(clouds)].reshape(1, len(clouds))

    if scratch.gpu is None:
        needed = nk.chamfers_packed_workspace(packed_query, packed_candidates, threads=0).fastest_bytes
        if scratch.workspace.nbytes < needed:
            scratch.workspace = np.empty(needed, dtype=np.uint8)
        nk.chamfers_packed(
            packed_query, packed_candidates, out=out, workspace=scratch.workspace if needed else None, threads=0
        )
    else:
        packed_query = packed_query.copy(scratch.gpu)
        packed_candidates = packed_candidates.copy(scratch.gpu)
        nk.chamfers_packed(packed_query, packed_candidates, out=out)
        nk.synchronize(scratch.gpu)
    return cast(list[float], np.asarray(out)[0].tolist())


def search_molecules(
    data: FingerprintedDataset,
    query: str,
    count: int,
    expansion: int,
    rerank_depth: int,
    backend: str,
) -> SearchResult:
    molecule = Chem.MolFromSmiles(query)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("Enter a valid SMILES string containing at least one atom")
    query_smiles = Chem.MolToSmiles(molecule)
    residency: Literal["ram", "vram"] = "vram" if backend == "Apple Metal" else "ram"
    if residency == "vram" and sys.platform != "darwin":
        raise RuntimeError("Apple Metal requires macOS")

    resource_key = f"search_resources_{residency}"
    if resource_key not in st.session_state:
        # The viewer submits one query at a time.
        executor = Executor.for_vram() if residency == "vram" else Executor.for_ram(threads=1)
        st.session_state[resource_key] = executor, Arena(executor)
    executor, arena = st.session_state[resource_key]
    started = perf_counter()
    matches = data.search_fingerprints(
        packed_ecfp4(molecule).reshape(1, -1), count, expansion, residency, executor=executor, arena=arena
    )[0]
    seconds = perf_counter() - started
    rows = data.lookup([key for key, _ in matches])

    hits: list[tuple[str, int, float]] = []
    query_row: int | None = None
    for key, distance in matches:
        if (hit := rows.get(key)) is None:
            continue
        smiles, row = hit
        if (
            distance == 0
            and (matching_molecule := Chem.MolFromSmiles(smiles)) is not None
            and Chem.MolToSmiles(matching_molecule) == query_smiles
        ):
            if query_row is None:
                query_row = row
            continue
        hits.append((smiles, row, distance))

    window = hits[: max(rerank_depth, TILES - 1)]
    conformer_rows = {row for _, row, _ in window}
    if query_row is not None:
        conformer_rows.add(query_row)
    conformers = data.conformers(conformer_rows)
    query_molecule, query_provenance = geometry(molecule, conformers.get(query_row) if query_row is not None else None)
    query_cloud = heavy_atom_coordinates(query_molecule) if rerank_depth and query_molecule is not None else None
    if query_cloud is None or not len(query_cloud):
        rerank_depth = 0
        window = window[: TILES - 1]
    rendered = [geometry(Chem.MolFromSmiles(smiles), conformers.get(row)) for smiles, row, _ in window]

    shape_distances: dict[int, float] = {}
    if rerank_depth and query_cloud is not None:
        candidates = []
        clouds = []
        for index, (candidate, _) in enumerate(rendered[:rerank_depth]):
            if candidate is not None and len(cloud := heavy_atom_coordinates(candidate)):
                candidates.append(index)
                clouds.append(cloud)
        if clouds:
            distances = chamfer_distances(query_cloud, clouds, residency)
            shape_distances = dict(zip(candidates, distances, strict=True))

    query_molblock = Chem.MolToMolBlock(query_molecule) if query_molecule is not None else None
    tiles = [Tile(query_smiles, query_molblock, query_provenance, "Query")]
    order = sorted(range(len(window)), key=lambda index: shape_distances.get(index, float("inf")))
    for index in order[: TILES - 1]:
        smiles, _, distance = window[index]
        candidate, provenance = rendered[index]
        score = f"Hamming {distance:.0f}"
        if index in shape_distances:
            score = f"Chamfer {shape_distances[index]:.2f} · {score}"
        tiles.append(Tile(smiles, Chem.MolToMolBlock(candidate) if candidate is not None else None, provenance, score))
    return SearchResult(backend, seconds, len(matches), bool(shape_distances), tuple(tiles))


st.set_page_config(page_icon="⚗️", page_title="USearchMolecules", layout="wide", initial_sidebar_state="collapsed")
st.title("USearchMolecules")

random_query = st.sidebar.button("Random molecule")
spin = st.sidebar.toggle("Spin the molecules", value=True)
zoom = st.sidebar.toggle("Zoom with the scroll wheel", value=False)

dataset_directory = os.environ.get("USEARCHMOLECULES_DATA_DIR", "data/example")
try:
    data = get_dataset(dataset_directory)
    if random_query or "query_smiles" not in st.session_state:
        st.session_state.query_smiles = data.random_smiles()
except (OSError, IndexError, ValueError) as error:
    st.error(f"Could not read the collection at {dataset_directory}. {error}")
    st.stop()

with st.form("search_settings"):
    query_smiles = st.text_input("SMILES", key="query_smiles")
    with st.expander("Search settings"):
        backend = st.radio("Backend", ("CPU", "Apple Metal"), horizontal=True)
        max_results = st.slider("Fingerprint candidates", 1, 1000, 100)
        expansion = st.slider("Graph search expansion", 16, 8192, 4096, step=16)
        rerank_depth = st.slider("Candidates to rerank by shape", 0, 200, 50)
    submitted = st.form_submit_button("Search")

if submitted or random_query:
    try:
        st.session_state.search_result = search_molecules(
            data, query_smiles, max_results, expansion, rerank_depth, backend
        )
    except (OSError, RuntimeError, ValueError, BufferError, LookupError) as error:
        st.error(f"{backend} search failed. {error}")

result: SearchResult | None = st.session_state.get("search_result")
if result is None:
    st.stop()

shown = len(result.tiles) - 1
st.success(
    f"{result.backend} found {result.match_count} fingerprint matches in {result.seconds:.3f} seconds. "
    f"Showing {shown} neighbours."
)
if not shown:
    st.warning("Fetch more fingerprint candidates or try another query.")
st.caption(
    "Fingerprint scores are ECFP4 Hamming distances in bits. "
    + ("Shape scores are Chamfer distances between heavy-atom clouds." if result.reranked else "")
)

tiles_html = ""
for position, tile in enumerate(result.tiles):
    # Checkerboard, so neighbouring tiles stay distinguishable without a border.
    alternate = " alternate" if position % 3 else ""
    tiles_html += f"""
        <div class="tile{alternate}">
            <h3>{escape(tile.smiles)}</h3>
            <div class="viewer" id="viewer{position}"></div>
            <div class="footer">
                <span class="badge">{escape(tile.provenance)}</span>
                <span class="badge score">{escape(tile.score)}</span>
            </div>
        </div>
    """

molblocks = json.dumps([tile.molblock for tile in result.tiles]).replace("<", "\\u003c")

# A 2x2 grid of tiles, each holding a centred title, a 3Dmol.js canvas that grows to fill whatever
# room the tile has, and a footer naming the geometry on the left and the distance on the right.
# Both palettes ship to the browser and it picks between them, because Streamlit's theme toggle
# restyles the page without rerunning the script, and a colour chosen here would outlive the switch.
components.html(
    rf"""
    <style>
        :root {{
            --tile: #FFFFFF; --tile-alternate: #F0F2F6;
            --badge: #FFFFFF; --text: #31333F; --muted: #6E7180; --accent: #FF4B4B;
        }}
        :root[data-theme="dark"] {{
            --tile: #0E1117; --tile-alternate: #1A1D24;
            --badge: #262730; --text: #FAFAFA; --muted: #A3A8B8;
        }}
        body {{ margin: 0; }}
        .tiles-container {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            grid-template-rows: 1fr 1fr;
            height: {GRID_HEIGHT}px;
            width: 100%;
        }}
        .tile {{
            display: flex;
            flex-direction: column;
            position: relative;
            overflow: hidden;
            background-color: var(--tile);
            color: var(--text);
            font-family: 'Source Sans Pro', -apple-system, sans-serif;
        }}
        .tile.alternate {{ background-color: var(--tile-alternate); }}
        h3 {{
            text-align: center;
            overflow-wrap: anywhere;
            margin: 12px 10px 0;
            font-size: 15px;
        }}
        .viewer {{ flex: 1; position: relative; margin-bottom: 34px; }}
        .footer {{
            position: absolute;
            bottom: 10px;
            left: 12px;
            right: 12px;
            display: flex;
            justify-content: space-between;
            gap: 8px;
        }}
        .badge {{
            background-color: var(--badge);
            border-radius: 12px;
            padding: 4px 10px;
            box-shadow: 0 0 5px rgba(0,0,0,0.2);
            font-size: 12px;
            color: var(--muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .score {{ color: var(--accent); font-weight: bold; }}
    </style>

    <script>
        // The host page carries no theme attribute, so its background luminance is the signal.
        function hostTheme() {{
            try {{
                const rgb = getComputedStyle(window.parent.document.body).backgroundColor;
                const [r, g, b] = rgb.match(/\d+/g).map(Number);
                return r * 0.299 + g * 0.587 + b * 0.114 < 128 ? "dark" : "light";
            }} catch (error) {{
                return "light";
            }}
        }}
        document.documentElement.dataset.theme = hostTheme();
    </script>

    <div class="tiles-container">{tiles_html}</div>

    <script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"></script>
    <script>
        const molblocks = {molblocks};
        const spin = {json.dumps(spin)};
        const zoom = {json.dumps(zoom)};

        function tileColor(position) {{
            const name = position % 3 ? "--tile-alternate" : "--tile";
            return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
        }}

        const viewers = molblocks.map((molblock, position) => {{
            const element = document.getElementById("viewer" + position);
            if (!molblock) {{
                element.innerHTML = "<p style='text-align:center'>No renderable geometry</p>";
                return null;
            }}
            const viewer = $3Dmol.createViewer(element, {{ backgroundColor: tileColor(position) }});
            viewer.addModel(molblock, "mol");
            viewer.setStyle({{}}, {{ stick: {{}} }});
            viewer.zoomTo();
            viewer.render();
            if (spin) viewer.spin("y", 0.5);
            // 3Dmol binds the wheel itself, so the event has to be taken before it reaches the canvas.
            if (!zoom) {{
                element.addEventListener("wheel", (event) => event.stopPropagation(), {{ capture: true }});
            }}
            return {{ viewer, position }};
        }}).filter(Boolean);

        function applyTheme() {{
            document.documentElement.dataset.theme = hostTheme();
            viewers.forEach(({{ viewer, position }}) => {{
                viewer.setBackgroundColor(tileColor(position));
                viewer.render();
            }});
        }}
        new MutationObserver(applyTheme).observe(window.parent.document.documentElement, {{
            attributes: true, subtree: true, attributeFilter: ["class", "style"],
        }});

        // 3Dmol sizes its canvas once at creation, so it has to be told when the tile changes.
        new ResizeObserver(() => viewers.forEach(({{ viewer }}) => {{ viewer.resize(); viewer.render(); }}))
            .observe(document.querySelector(".tiles-container"));
    </script>
    """,
    height=GRID_HEIGHT,
)
