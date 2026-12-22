"""Download, prepare and verify the six PertTRACE within-context benchmarks."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import zipfile
from urllib.request import Request, urlopen

import yaml
import hashlib
import shutil

import h5py
from tqdm.auto import tqdm
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class DatasetBundle:
    root: Path
    gene_names: List[str]
    pathway_names: List[str]
    gene_metadata: np.ndarray | sparse.csr_matrix
    pathway_metadata: np.ndarray | sparse.csr_matrix
    gene_feature_ids: List[str]
    pathway_feature_ids: List[str]
    representation_manifest: Dict[str, Any]
    x: np.ndarray
    y: np.ndarray
    sample_ids: List[str]
    split: np.ndarray
    is_control: np.ndarray
    conditions: List[str]
    perturbed_gene_lists: List[List[str]]
    perturbed_gene_indices: List[np.ndarray]
    edge_indices: Dict[str, np.ndarray]
    edge_frames: Dict[str, pd.DataFrame]
    perturbation_sign: float = -1.0
    gene_applicability: np.ndarray | None = None
    pathway_applicability: np.ndarray | None = None

    @property
    def num_genes(self) -> int:
        return len(self.gene_names)

    @property
    def measured(self):
        return int(self.representation_manifest.get("num_measured_genes", self.num_genes))

    @property
    def num_pathways(self) -> int:
        return len(self.pathway_names)

    def split_indices(self, split_name: str, perturbed_only: bool = False) -> np.ndarray:
        mask = self.split == split_name
        if perturbed_only:
            mask = mask & (~self.is_control.astype(bool))
        return np.nonzero(mask)[0]

    def control_indices(self) -> np.ndarray:
        return np.nonzero(self.is_control.astype(bool))[0]

    def perturbation_indices(self, split_name: str | None = None) -> np.ndarray:
        mask = ~self.is_control.astype(bool)
        if split_name is not None:
            mask = mask & (self.split == split_name)
        return np.nonzero(mask)[0]

    def x_rows(self, indices: Sequence[int]) -> np.ndarray:
        return np.asarray(self.x[np.asarray(indices, dtype=np.int64)], dtype=np.float32)


class PerturbationDataset:
    def __init__(self, bundle: DatasetBundle, indices: Sequence[int]):
        self.bundle = bundle
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> Dict[str, np.ndarray]:
        idx = int(self.indices[item])
        z = np.zeros((self.bundle.num_genes,), dtype=np.float32)
        perturbed_idx = self.bundle.perturbed_gene_indices[idx]
        if perturbed_idx.size > 0:
            z[perturbed_idx] = self.bundle.perturbation_sign
        return {
            "index": np.array(idx, dtype=np.int64),
            "x": self.bundle.x[idx].astype(np.float32),
            "y": self.bundle.y[idx].astype(np.float32),
            "z": z,
            "is_control": np.array(self.bundle.is_control[idx], dtype=np.float32),
        }


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path, keep_default_na=False)


def _array_digest(value: np.ndarray) -> str:
    if sparse.issparse(value):
        value = value.toarray()
    contiguous = np.ascontiguousarray(value)
    header = json.dumps(
        {"shape": list(contiguous.shape), "dtype": str(contiguous.dtype)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256()
    digest.update(header.encode("utf-8"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _parse_perturbed_gene_lists(raw_values: Iterable[str]) -> List[List[str]]:
    gene_lists: List[List[str]] = []
    for value in raw_values:
        if pd.isna(value) or str(value).strip() == "":
            gene_lists.append([])
            continue
        genes = [token.strip() for token in str(value).split(";") if token.strip()]
        gene_lists.append(genes)
    return gene_lists


def _edge_to_index(
    frame: pd.DataFrame,
    source_col: str,
    target_col: str,
    source_map: Dict[str, int],
    target_map: Dict[str, int],
) -> np.ndarray:
    missing_sources = sorted(set(frame[source_col]) - set(source_map))
    missing_targets = sorted(set(frame[target_col]) - set(target_map))
    if missing_sources or missing_targets:
        raise ValueError(
            "Edge table contains unknown nodes. "
            f"Missing sources={missing_sources[:5]}, missing targets={missing_targets[:5]}"
        )
    src = frame[source_col].map(source_map).to_numpy(dtype=np.int64)
    dst = frame[target_col].map(target_map).to_numpy(dtype=np.int64)
    return np.stack([src, dst], axis=0)


def load_dataset_bundle(root: str | Path, expression_root: str | Path | None = None) -> DatasetBundle:
    """Read sparse evidence and memory-map expression; sources remain read-only."""
    root = Path(root)
    genes_df = _load_csv(root / "genes.csv")
    pathways_df = _load_csv(root / "pathways.csv")
    samples_df = _load_csv(root / "samples.csv")

    expression_root = Path(expression_root) if expression_root is not None else root
    if expression_root.resolve() != root.resolve():
        # Check matrix row/column order before combining separately stored assets.
        for name, columns in (
            ("genes.csv", ["gene"]),
            ("samples.csv", ["sample_id", "condition", "is_control", "perturbed_genes", "split"]),
        ):
            reference = _load_csv(expression_root / name)
            packaged = genes_df if name == "genes.csv" else samples_df
            if name == "samples.csv" and "reference_control_index" in packaged:
                columns = columns + ["reference_control_index"]
            if name == "genes.csv" and "source_gene_id" in packaged:
                columns = columns + ["source_gene_id"]
            if not set(columns).issubset(reference.columns) or not reference[columns].fillna("").astype(
                str
            ).equals(packaged[columns].fillna("").astype(str)):
                raise ValueError(
                    f"External expression pairing or order differs from {name}. "
                    "Use --data-dir to select that complete processed bundle."
                )
        for directory in (root, expression_root):
            references = directory / "reference_control_indices.npy"
            if references.exists():
                if "reference_control_index" not in samples_df or not np.array_equal(
                    np.load(references, allow_pickle=False), samples_df.reference_control_index.to_numpy()
                ):
                    raise ValueError(f"Reference-control indices differ from samples.csv: {references}")
    x = np.load(expression_root / "x.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(expression_root / "y.npy", mmap_mode="r", allow_pickle=False)

    gene_names = genes_df["gene"].astype(str).tolist()
    pathway_names = pathways_df["pathway"].astype(str).tolist()
    if len(set(gene_names)) != len(gene_names) or len(set(pathway_names)) != len(pathway_names):
        raise ValueError("Gene and pathway labels must be unique; canonical IDs may repeat.")
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_names)}
    pathway_to_idx = {pathway: idx for idx, pathway in enumerate(pathway_names)}

    if x.shape != y.shape:
        raise ValueError(f"x and y shapes must match, got {x.shape} and {y.shape}")
    if x.shape[0] != len(samples_df):
        raise ValueError("samples.csv row count must match x/y first dimension.")
    if x.shape[1] != len(gene_names):
        raise ValueError("x/y second dimension must match number of genes.")

    if (root / "gene_metadata.npz").exists():
        gene_metadata = sparse.load_npz(root / "gene_metadata.npz").astype(np.float32)
    elif (root / "gene_metadata.npy").exists():
        gene_metadata = np.load(root / "gene_metadata.npy").astype(np.float32)
    else:
        meta_cols = [col for col in genes_df.columns if col.startswith("meta_")]
        gene_metadata = (
            genes_df[meta_cols].to_numpy(dtype=np.float32)
            if meta_cols
            else np.zeros((len(gene_names), 0), dtype=np.float32)
        )

    if gene_metadata.shape[0] != len(gene_names):
        raise ValueError("gene_metadata first dimension must match number of genes.")

    if (root / "pathway_metadata.npz").exists():
        pathway_metadata = sparse.load_npz(root / "pathway_metadata.npz").astype(np.float32)
    elif (root / "pathway_metadata.npy").exists():
        pathway_metadata = np.load(root / "pathway_metadata.npy").astype(np.float32)
    else:
        pathway_meta_cols = [col for col in pathways_df.columns if col.startswith("meta_")]
        pathway_metadata = (
            pathways_df[pathway_meta_cols].to_numpy(dtype=np.float32)
            if pathway_meta_cols
            else np.zeros((len(pathway_names), 0), dtype=np.float32)
        )

    if pathway_metadata.shape[0] != len(pathway_names):
        raise ValueError("pathway_metadata first dimension must match number of pathways.")

    manifest_path = root / "representation_manifest.json"
    if not manifest_path.exists():
        manifest_path = root / "manifest.json"
    representation_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            representation_manifest = json.load(handle)
        for key, matrix in (
            ("gene_metadata_digest", gene_metadata),
            ("pathway_metadata_digest", pathway_metadata),
        ):
            expected = representation_manifest.get(key)
            if expected and _array_digest(matrix) != expected:
                raise ValueError(
                    f"{key} does not match {manifest_path.name}; representation columns may have drifted."
                )
        expected_dim = representation_manifest.get("num_features")
        if expected_dim is not None:
            for label, matrix in (("gene", gene_metadata), ("pathway", pathway_metadata)):
                if matrix.shape[1] != int(expected_dim):
                    raise ValueError(
                        f"{label}_metadata has {matrix.shape[1]} columns, expected {expected_dim} from {manifest_path.name}."
                    )

    dictionary_path = root / "feature_dictionary.csv"
    if dictionary_path.exists():
        dictionary_df = _load_csv(dictionary_path)
        if "feature_id" not in dictionary_df.columns:
            raise ValueError("feature_dictionary.csv requires a feature_id column.")
        shared_feature_ids = dictionary_df["feature_id"].astype(str).tolist()
        if gene_metadata.shape[1] != len(shared_feature_ids) or pathway_metadata.shape[1] != len(
            shared_feature_ids
        ):
            raise ValueError("feature_dictionary.csv length must match both white-box metadata matrices.")
        gene_feature_ids = list(shared_feature_ids)
        pathway_feature_ids = list(shared_feature_ids)
    else:
        gene_meta_cols = [col for col in genes_df.columns if col.startswith("meta_")]
        pathway_meta_cols = [col for col in pathways_df.columns if col.startswith("meta_")]
        gene_feature_ids = (
            gene_meta_cols
            if len(gene_meta_cols) == gene_metadata.shape[1]
            else [f"gene_meta::{index}" for index in range(gene_metadata.shape[1])]
        )
        pathway_feature_ids = (
            pathway_meta_cols
            if len(pathway_meta_cols) == pathway_metadata.shape[1]
            else [f"pathway_meta::{index}" for index in range(pathway_metadata.shape[1])]
        )

    perturbed_gene_lists = _parse_perturbed_gene_lists(samples_df["perturbed_genes"].fillna(""))
    perturbed_gene_indices: List[np.ndarray] = []
    for genes in perturbed_gene_lists:
        indices = []
        for gene in genes:
            if gene not in gene_to_idx:
                raise ValueError(f"Unknown perturbed gene '{gene}' in samples.csv")
            indices.append(gene_to_idx[gene])
        perturbed_gene_indices.append(np.asarray(indices, dtype=np.int64))

    edge_frames = {
        "gg": _load_csv(root / "edges_gg.csv"),
        "tg": _load_csv(root / "edges_tg.csv"),
        "gp": _load_csv(root / "edges_gp.csv"),
        "pp": _load_csv(root / "edges_pp.csv"),
    }
    edge_indices = {
        "gg": _edge_to_index(edge_frames["gg"], "src", "dst", gene_to_idx, gene_to_idx),
        "tg": _edge_to_index(edge_frames["tg"], "src", "dst", gene_to_idx, gene_to_idx),
        "gp": _edge_to_index(edge_frames["gp"], "src", "dst", gene_to_idx, pathway_to_idx),
        "pp": _edge_to_index(edge_frames["pp"], "src", "dst", pathway_to_idx, pathway_to_idx),
    }

    n_measured = representation_manifest.get("num_measured_genes", len(gene_names))
    if not 0 < n_measured <= len(gene_names):
        raise ValueError("Invalid measured panel length")
    if representation_manifest.get("schema") == "perttrace.bundle.v2":
        if samples_df.groupby("condition").split.nunique().max() != 1:
            raise ValueError("Within-context split leakage")
        if (samples_df.is_control.astype(bool) != (samples_df.condition == "ctrl")).any():
            raise ValueError("Condition/control labels disagree")
        if samples_df.source_row.duplicated().any():
            raise ValueError("Duplicate source rows")
    return DatasetBundle(
        root=root,
        gene_names=gene_names,
        pathway_names=pathway_names,
        gene_metadata=gene_metadata,
        pathway_metadata=pathway_metadata,
        gene_feature_ids=gene_feature_ids,
        pathway_feature_ids=pathway_feature_ids,
        representation_manifest=representation_manifest,
        x=x,
        y=y,
        sample_ids=samples_df["sample_id"].astype(str).tolist(),
        split=samples_df["split"].astype(str).to_numpy(),
        is_control=samples_df["is_control"].astype(np.int64).to_numpy(),
        conditions=samples_df["condition"].astype(str).tolist(),
        perturbed_gene_lists=perturbed_gene_lists,
        perturbed_gene_indices=perturbed_gene_indices,
        edge_indices=edge_indices,
        edge_frames=edge_frames,
        perturbation_sign=float(representation_manifest.get("perturbation_sign", -1.0)),
        gene_applicability=np.load(root / "gene_applicability.npy")
        if (root / "gene_applicability.npy").exists()
        else None,
        pathway_applicability=np.load(root / "pathway_applicability.npy")
        if (root / "pathway_applicability.npy").exists()
        else None,
    )


def _assign_condition_splits(
    conditions: Sequence[str], control_mask: np.ndarray, val_fraction: float, test_fraction: float, seed: int
) -> List[str]:
    unique = sorted({c for c, ctrl in zip(conditions, control_mask) if not ctrl})
    if len(unique) < 3 or not 0 < val_fraction + test_fraction < 1:
        raise ValueError(
            "At least three conditions and nonempty train/validation/test partitions are required."
        )
    shuffled = np.asarray(unique, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    ntest = max(1, round(len(unique) * test_fraction))
    nval = max(1, round(len(unique) * val_fraction))
    if ntest + nval >= len(unique):
        raise ValueError("Split fractions leave no training conditions.")
    test, val = set(shuffled[:ntest]), set(shuffled[ntest : ntest + nval])
    return [
        "train" if ctrl else "test" if c in test else "val" if c in val else "train"
        for c, ctrl in zip(conditions, control_mask)
    ]


ROOT = Path(__file__).resolve().parent
ALIGN = ROOT / "prior graph" / "alignment"
EVIDENCE = ROOT / "evidence space"
SCORES = EVIDENCE / "edge evidence" / "edge evidence score"
STATE_URL = (
    "https://huggingface.co/datasets/arcinstitute/State-Replogle-Filtered/"
    "resolve/d790193bb2c93726541a75ca3fa873a92ed44da5/replogle_concat.h5ad"
)
STATE_SHA = "a7992a6109d589f2d49c2eaccff45a9f860418af23125d41b80d8e3929a33d56"


@dataclass(frozen=True)
class Release:
    folder: str
    filename: str
    url: str
    sha256: str  # H5AD, including for GEARS ZIP downloads
    cells: int
    controls: int
    genes: int
    targets: int

    @property
    def context(self):
        return self.folder.split()[-1]


RELEASES = {
    "adamson": Release(
        "Adamson K562",
        "perturb_processed.h5ad",
        "https://dataverse.harvard.edu/api/access/datafile/6154417",
        "a737244a4e4c7cc20c0265185417523af8295769b23af274ac23be61fed25f91",
        68603,
        24263,
        5060,
        86,
    ),
    "norman": Release(
        "Norman K562",
        "perturb_processed.h5ad",
        "https://dataverse.harvard.edu/api/access/datafile/6154020",
        "23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0",
        91205,
        7353,
        5045,
        105,
    ),
    "replogle_k562": Release(
        "Replogle K562",
        "K562_essential_raw_singlecell_01.h5ad",
        "https://ndownloader.figshare.com/files/35773219",
        "3e5a63a9e892b21029bb55fca4e12517a49aad7af6c14133ca63d12cf68c6cee",
        161163,
        10691,
        8563,
        1087,
    ),
    "rpe1": Release(
        "Replogle RPE1",
        "rpe1_raw_singlecell_01.h5ad",
        "https://ndownloader.figshare.com/files/35775606",
        "9b05ef1f81526216fa008d677e9e0d03dce9a2f7a95499a4fb81e505e9d88ef1",
        161313,
        11485,
        8749,
        1534,
    ),
    "jurkat": Release(
        "Nadig Jurkat", "replogle_concat.h5ad", STATE_URL, STATE_SHA, 184470, 12013, 6546, 1537
    ),
    "hepg2": Release("Nadig HepG2", "replogle_concat.h5ad", STATE_URL, STATE_SHA, 96616, 4976, 6546, 1340),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, checksum=None):
    """Resume partial files only when the server confirms the requested offset."""
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        start = partial.stat().st_size if partial.exists() else 0
        req = Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        try:
            with urlopen(req, timeout=120) as response:
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("Mismatched download range")
                else:
                    start = 0
                size = int(response.headers.get("Content-Length", 0))
                with partial.open("ab" if start else "wb") as dest, tqdm(
                    total=start + size if size else None,
                    initial=start,
                    desc=path.name,
                    unit="B",
                    unit_scale=True,
                ) as bar:
                    for block in iter(lambda: response.read(4 << 20), b""):
                        dest.write(block)
                        bar.update(len(block))
                if size and partial.stat().st_size != start + size:
                    raise IOError("Incomplete response")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if checksum and digest(partial) != checksum:
        raise ValueError(f"Download checksum failed. Inspect {partial} before retrying.")
    if path.suffix == ".zip" and not zipfile.is_zipfile(partial):
        raise ValueError(f"Expected a GEARS ZIP archive at {partial}")
    partial.replace(path)


def acquire(key, base, supplied=None, online=True):
    release = RELEASES[key]
    raw = base / ("_shared/STATE" if key in ("jurkat", "hepg2") else release.folder) / "raw"
    path = supplied or raw / release.filename
    if not supplied and not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        if key in ("adamson", "norman"):
            archive = raw / f"{key}.zip"
            if not archive.exists() and online:
                download(release.url, archive)
            with zipfile.ZipFile(archive) as z:
                matches = [n for n in z.namelist() if Path(n).name == release.filename]
                if len(matches) != 1:
                    raise ValueError("Expected exactly one GEARS expression file")
                partial = path.with_suffix(".h5ad.part")
                with z.open(matches[0]) as src, partial.open("wb") as dest:
                    shutil.copyfileobj(src, dest, length=4 << 20)
                if digest(partial) != release.sha256:
                    raise ValueError(f"Unexpected GEARS release in {archive}")
                partial.replace(path)
                return path
        elif online:
            download(release.url, path, release.sha256)
            return path
    if digest(path) != release.sha256:
        raise ValueError(f"Unrecognized {key} release. Check SHA-256 of {path}")
    return path


def column(group, name):
    """Decode current AnnData categoricals and legacy GEARS/10x encodings."""
    node = group[name]
    if isinstance(node, h5py.Group):
        categories, codes = node["categories"], node["codes"][:]
    elif "__categories" in group and name in group["__categories"]:
        categories, codes = group["__categories"][name], node[:]
    elif "categories" in node.attrs:
        categories, codes = node.file[node.attrs["categories"]], node[:]
    else:
        return node.asstr()[:] if node.dtype.kind in "OS" else node[:].astype(str)
    if np.any(codes < 0) or np.any(codes >= len(categories)):
        raise ValueError(f"Invalid categorical codes for {name}")
    values = categories.asstr()[:] if categories.dtype.kind in "OS" else categories[:].astype(str)
    return values[codes]


def canonical(label):
    tokens = sorted(g for g in label.split("+") if g != "ctrl")
    return "+".join(tokens + ["ctrl"] if len(tokens) == 1 else tokens) or "ctrl"


def norman_partition(conditions, split_file):
    """Use supplied GEARS split lists. Keep only seen+seen combinations at test time."""
    raw = json.loads(split_file.read_text("utf8"))
    parts = {s: {canonical(x) for x in raw[s]} - {"ctrl"} for s in ("train", "val", "test")}
    known = set(conditions)
    if any(group - known for group in parts.values()):
        raise ValueError("GEARS split contains unknown conditions")
    if sum(map(len, parts.values())) != len(set.union(*parts.values())):
        raise ValueError("GEARS split overlaps after target canonicalization")
    parts["test"] = {
        c
        for c in parts["test"]
        if "ctrl" not in c.split("+") and all(g + "+ctrl" in parts["train"] for g in c.split("+"))
    }
    if not all(parts.values()):
        raise ValueError("Empty GEARS partition after seen+seen restriction")
    return {c: s for s, group in parts.items() for c in group} | {"ctrl": "train"}


def make_unique(names):
    reserved, counts, labels = set(names), {}, []
    for name in names:
        i = counts.get(name, 0)
        while i and f"{name}-{i}" in reserved:
            i += 1
        labels.append(name if i == 0 else f"{name}-{i}")
        counts[name] = i + 1
    return labels


def resolve_targets(key, panel, targets):
    """Append unmeasured interventions as graph inputs, never as evaluated genes."""
    if key in ("adamson", "norman"):
        if targets - set(panel.source_symbol):
            raise ValueError("Unknown GEARS target")
        return panel, {t: t for t in targets}
    nadig = key in ("jurkat", "hepg2")
    path = ALIGN / (f"{key}_mapping.tsv" if nadig else "gene_mapping.tsv")
    mapping = pd.read_csv(path, sep="\t", keep_default_na=False)
    mapping = mapping[mapping.role == "perturbation_target"]
    if not nadig:
        mapping = mapping[mapping.dataset == key]
    nodes = pd.read_csv(ROOT / "prior graph/nodes.tsv", sep="\t", keep_default_na=False)
    node_ids = dict(zip(nodes.node_id, nodes.row_index))
    extra, resolved = [], {}
    for target in sorted(targets):
        (node,) = mapping.loc[mapping.source_symbol == target, "node_id"].unique()
        candidates = panel.loc[panel.node_id == node, "source_symbol"].tolist()
        if target in candidates:
            resolved[target] = target
        elif len(candidates) == 1:
            resolved[target] = candidates[0]
        elif candidates:
            raise ValueError(f"Ambiguous target {target}")
        else:
            name = f"target::{target}"
            extra.append(
                dict(
                    matrix_feature_index=len(panel) + len(extra),
                    source_gene_id="",
                    source_symbol=name,
                    node_id=node,
                    global_node_index=node_ids[node],
                )
            )
            resolved[target] = name
    return pd.concat([panel, pd.DataFrame(extra)], ignore_index=True), resolved


def annotations(handle, key, seed, split_file=None):
    release = RELEASES[key]
    obs, var = handle["obs"], handle["var"]
    panel = pd.read_csv(ALIGN / f"{key}.tsv", sep="\t", keep_default_na=False)
    gears = key in ("adamson", "norman")
    state = key in ("jurkat", "hepg2")
    names = column(var, "gene_name_index" if state else "gene_name")
    if state:
        panel.source_symbol = make_unique(panel.source_symbol)
        panel = panel.set_index("source_symbol").loc[names].reset_index()
        panel.matrix_feature_index = np.arange(len(panel))
    else:
        ids = column(var, "_index" if key == "adamson" else "gene_id")
        if not (np.array_equal(panel.source_gene_id, ids) and np.array_equal(panel.source_symbol, names)):
            raise ValueError("H5AD gene order differs from the frozen alignment")
        panel.source_symbol = make_unique(names)

    source = column(obs, "condition" if gears else "gene")
    rows = np.arange(len(source))
    if gears:
        if not np.array_equal(source == "ctrl", obs["control"][:].astype(bool)):
            raise ValueError("GEARS controls and labels disagree")
        conditions = np.array([canonical(s) for s in source])
        control = conditions == "ctrl"
    else:
        if state:
            rows = np.flatnonzero(column(obs, "cell_line") == key)
            expected = json.loads((ALIGN / "state_targets.json").read_text("utf8"))["targets"][key]
            if set(source[rows]) - {"non-targeting"} != set(expected):
                raise ValueError("Unexpected STATE targets")
        else:
            # The public TxPert cache preserves author row numbers in obs._index.
            with np.load(ALIGN / f"{key}_txpert.npz", allow_pickle=False) as cohort:
                rows = cohort["row"]
                if (
                    rows[0] < 0
                    or not np.all(np.diff(rows) > 0)
                    or not np.array_equal(source[rows], cohort["gene"])
                ):
                    raise ValueError("TxPert membership and raw cell labels disagree")
        control = source[rows] == "non-targeting"
        conditions = np.array(["ctrl" if c else f"{g}+ctrl" for c, g in zip(control, source[rows])])
    unique = set(conditions) - {"ctrl"}
    targets = {t for c in unique for t in c.split("+") if t != "ctrl"}
    if (len(rows), int(control.sum()), len(panel), len(targets), len(unique)) != (
        release.cells,
        release.controls,
        release.genes,
        release.targets,
        236 if key == "norman" else release.targets,
    ):
        raise ValueError(f"Unexpected {key} cohort, panel or target counts")
    panel, mapping = resolve_targets(key, panel, targets)
    partition = None
    if key == "norman":
        if sum(c.endswith("+ctrl") for c in unique) != 105:
            raise ValueError("Expected 105 singles and 131 doubles")
        partition = norman_partition(conditions, split_file) if split_file else None
        keep = np.array(
            [c in partition if partition else c == "ctrl" or c.endswith("+ctrl") for c in conditions]
        )
        rows, control, conditions = rows[keep], control[keep], conditions[keep]
    splits = (
        [partition[c] for c in conditions]
        if partition
        else _assign_condition_splits(conditions, control, 0.1, 0.2, seed)
    )
    controls = np.flatnonzero(control)
    refs = np.random.default_rng(seed + 1).choice(controls, len(rows), replace=True)
    refs[control] = controls
    samples = pd.DataFrame(
        dict(
            sample_id=column(obs, "cell_barcode")[rows],
            split=splits,
            is_control=control.astype(int),
            condition=conditions,
            perturbed_genes=[";".join(mapping[g] for g in c.split("+") if g != "ctrl") for c in conditions],
            cell_type=column(obs, "cell_type")[rows] if gears else release.context,
            dose_val=column(obs, "dose_val")[rows] if gears else np.where(control, "1", "1+1"),
            reference_control_index=refs,
            source_row=rows,
            source_condition=source[rows],
        )
    )
    return panel, samples


def normalize_counts(block, target_sum):
    if target_sum <= 0 or not np.isfinite(target_sum) or np.any(block != np.floor(block)):
        raise ValueError("Expected raw integer counts and a positive library target")
    totals = block.sum(axis=1, keepdims=True, dtype=np.float64)
    block *= target_sum / np.maximum(totals, 1.0)
    np.log1p(block, out=block)


def expression(handle, key, samples, out, width, chunk, target_sum):
    """Write selected rows sequentially, then gather fixed controls from the local mmap."""
    matrix = handle["X"]
    rows = samples.source_row.to_numpy()
    n = RELEASES[key].genes
    if isinstance(matrix, h5py.Group):
        if matrix.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected CSR X")
        shape = tuple(matrix.attrs["shape"])
        indptr = matrix["indptr"][:]
    else:
        shape = matrix.shape
    if shape != (len(handle["obs/cell_barcode"]), n):
        raise ValueError("Invalid expression dimensions")
    y = np.lib.format.open_memmap(out / "y.npy", "w+", dtype="float32", shape=(len(rows), width))
    for i in tqdm(range(0, len(rows), chunk), desc="Expression"):
        ids = rows[i : i + chunk]
        start, stop = ids[0], ids[-1] + 1
        if isinstance(matrix, h5py.Group):
            lo, hi = indptr[start], indptr[stop]
            block = sparse.csr_matrix(
                (matrix["data"][lo:hi], matrix["indices"][lo:hi], indptr[start : stop + 1] - lo),
                shape=(stop - start, n),
            )[ids - start].toarray()
        elif stop - start <= 4 * chunk:
            block = matrix[start:stop][ids - start]
        else:
            block = matrix[ids]
        block = block.astype(np.float32, copy=False)
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Invalid expression values")
        if key in ("replogle_k562", "rpe1"):
            normalize_counts(block, target_sum)
        y[i : i + len(ids), :n] = block
        y[i : i + len(ids), n:] = 0  # Placeholder only for graph inputs outside the measured panel.
    y.flush()
    refs = samples.reference_control_index.to_numpy()
    np.save(out / "reference_control_indices.npy", refs)
    controls = np.flatnonzero(samples.is_control)
    np.save(out / "control_mean.npy", y[controls, :n].mean(axis=0, dtype=np.float64).astype("float32"))
    x = np.lib.format.open_memmap(out / "x.npy", "w+", dtype="float32", shape=y.shape)
    for i in range(0, len(rows), chunk):
        x[i : i + chunk] = y[refs[i : i + chunk]]
    x.flush()


def compile_panel(key, panel, out, evidence):
    bundled = evidence is None
    if bundled:
        evidence = SCORES / RELEASES[key].folder
        if not evidence.exists():
            evidence.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=evidence.parent) as tmp:
                index = Path(tmp) / "measured_gene_index.tsv"
                panel.to_csv(index, sep="\t", index=False)
                result = Path(tmp) / "scores"
                subprocess.run(
                    [
                        sys.executable,
                        str(EVIDENCE / "build_evidence.py"),
                        "compile-edges",
                        "--measured",
                        str(index),
                        "--context",
                        RELEASES[key].context,
                        "--out",
                        str(result),
                    ],
                    check=True,
                )
                # The panel was a temporary input. Keep a permanent copy with its checksum.
                shutil.copyfile(index, result / index.name)
                meta = json.loads((result / "evidence_manifest.json").read_text("utf8"))
                meta["sources"]["measured"]["path"] = (evidence / index.name).relative_to(ROOT).as_posix()
                (result / "evidence_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", "utf8")
                result.rename(evidence)
    manifest = json.loads((evidence / "evidence_manifest.json").read_text("utf8"))
    if bundled:
        for source in manifest["sources"].values():
            if digest(ROOT / source["path"]) != source["sha256"]:
                raise ValueError(f"Frozen evidence input changed: {source['path']}. Recompile the panel.")
    actual = pd.read_csv(evidence / "gene_alignment.tsv", sep="\t", keep_default_na=False)
    if manifest["context"] != RELEASES[key].context or not panel.equals(actual[panel.columns]):
        raise ValueError("Evidence alignment or cellular context differs")
    for name in (
        "genes.csv",
        "pathways.csv",
        "gene_metadata.npz",
        "pathway_metadata.npz",
        "feature_dictionary.csv",
        "gene_applicability.npy",
        "pathway_applicability.npy",
        "gene_alignment.tsv",
        "evidence_audit.jsonl",
        "edge_mapping_audit.json",
        "edges_gg.csv",
        "edges_tg.csv",
        "edges_gp.csv",
        "edges_pp.csv",
    ):
        shutil.copyfile(evidence / name, out / name)
    return manifest


def prepare(key, path, output, seed, chunk, target_sum, split_file=None, evidence=None):
    if output.exists():
        raise FileExistsError(f"Use inspect or choose a new --out directory: {output}")
    if chunk < 1:
        raise ValueError("chunk_size must be positive")
    output.parent.mkdir(exist_ok=True, parents=True)
    release = RELEASES[key]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "bundle"
        work.mkdir()
        with h5py.File(path, "r") as handle:
            panel, samples = annotations(handle, key, seed, split_file)
            manifest = compile_panel(key, panel, work, evidence)
            samples.to_csv(work / "samples.csv", index=False)
            expression(handle, key, samples, work, len(panel), chunk, target_sum)
        perturbed = samples[samples.is_control == 0]
        splits = {
            s: sorted(perturbed.loc[perturbed.split == s, "condition"].unique().tolist())
            for s in ("train", "val", "test")
        }
        summary = dict(
            dataset=key,
            cells=len(samples),
            controls=int(samples.is_control.sum()),
            measured_genes=release.genes,
            input_only_nodes=len(panel) - release.genes,
            conditions={s: len(v) for s, v in splits.items()},
            perturbed_cells=perturbed.split.value_counts().to_dict(),
            edges=manifest["edges"],
            evidence_coverage=manifest["evidence_coverage"],
        )
        (work / "preprocess_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")
        manifest.update(
            schema="perttrace.bundle.v2",
            dataset=key,
            expression_prepared=True,
            perturbation_sign=1 if key == "norman" else -1,
            num_measured_genes=release.genes,
            source_url=release.url,
            source_sha256=release.sha256,
            random_seed=seed,
            condition_splits=splits,
            gears_split_sha256=digest(split_file) if split_file else None,
            preprocessing=(
                f"TxPert eligible rows, count normalization to {target_sum}, natural log1p"
                if key in ("rpe1", "replogle_k562")
                else "Preserved release X and ordered panel"
            ),
            node_feature_lineage="evidence space/node evidence/Compiled Tensor/feature_lineage.sqlite3",
            edge_card_index="evidence space/edge evidence/edge cards/all_edge_cards_index.tsv.gz",
            artifact_sha256={f.name: digest(f) for f in sorted(work.iterdir())},
        )
        (work / "representation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf8")
        work.rename(output)
    return summary


def inspect_bundle(path, verify=True):
    bundle = load_dataset_bundle(path)
    manifest = bundle.representation_manifest
    if verify:
        if "artifact_sha256" not in manifest:
            raise ValueError("Expected a PertTRACE v2 bundle with artifact checksums")
        for name, sha in manifest["artifact_sha256"].items():
            if digest(path / name) != sha:
                raise ValueError(f"Artifact checksum mismatch: {name}")
    samples = _load_csv(path / "samples.csv")
    refs = np.load(path / "reference_control_indices.npy")
    if (
        not np.array_equal(refs, samples.reference_control_index)
        or refs.min() < 0
        or refs.max() >= len(samples)
        or not bundle.is_control[refs].all()
    ):
        raise ValueError("Invalid reference controls")
    for start in range(0, len(refs), 512):
        if not np.array_equal(bundle.x[start : start + 512], bundle.y[refs[start : start + 512]]):
            raise ValueError("Expression/reference mismatch")
    return json.loads((path / "preprocess_summary.json").read_text("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "prepare", "inspect"], nargs="?")
    parser.add_argument("--dataset", "--datasets", nargs="+", choices=RELEASES)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--base", type=Path, default=ROOT / "data")
    parser.add_argument("--h5ad", type=Path, help="Use a local pinned H5AD instead of downloading")
    parser.add_argument("--out", "--data-dir", type=Path)
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--gears-split", type=Path, help="Norman GEARS train/val/test JSON for doubles")
    parser.add_argument("--offline", action="store_true", help="Use local H5AD or GEARS archive only")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse an already prepared bundle")
    args = parser.parse_args()
    if args.command is None:
        args.command = "prepare"
        args.resume = True
    cfg = yaml.safe_load(args.config.read_text("utf8"))["data"]
    keys = args.dataset or [cfg["dataset"]]
    if len(keys) > 1 and (args.h5ad or args.out or args.evidence_dir):
        parser.error("Explicit paths require a single dataset")
    if args.gears_split and (keys != ["norman"] or not args.out):
        parser.error("--gears-split requires --dataset norman and a separate --out")
    for key in keys:
        output = args.out or args.base / RELEASES[key].folder / "processed"
        if not args.out and not args.dataset and args.base == ROOT / "data":
            output = args.config.resolve().parent / cfg["root"]
        if args.command == "inspect" or (args.command == "prepare" and args.resume and output.exists()):
            report = inspect_bundle(output)
            if args.dataset and report["dataset"] != key:
                raise ValueError("Requested dataset differs from the prepared bundle")
            if args.command == "prepare":
                meta = json.loads((output / "representation_manifest.json").read_text("utf8"))
                if (
                    report["dataset"] != key
                    or meta["random_seed"] != cfg["seed"]
                    or meta["gears_split_sha256"] != (digest(args.gears_split) if args.gears_split else None)
                    or (
                        key in ("replogle_k562", "rpe1")
                        and meta["preprocessing"]
                        != f"TxPert eligible rows, count normalization to {cfg['replogle_target_sum']}, natural log1p"
                    )
                    or args.evidence_dir
                    or (args.h5ad and digest(args.h5ad) != meta["source_sha256"])
                ):
                    parser.error("Changed inputs or configuration. Choose a fresh --out.")
        else:
            path = acquire(key, args.base, args.h5ad, not args.offline)
            report = dict(source=str(path), sha256=RELEASES[key].sha256)
            if args.command == "prepare":
                report = prepare(
                    key,
                    path,
                    output,
                    cfg["seed"],
                    cfg["chunk_size"],
                    cfg["replogle_target_sum"],
                    args.gears_split,
                    args.evidence_dir,
                )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
