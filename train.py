"""Train, evaluate and export PertTRACE mediator selections.

The workflow calibrates the graph on control cells, freezes its edge weights,
trains perturbation responses with paired mediator deletion, selects epochs
using validation error, and evaluates held-out perturbation conditions.
Run `python train.py --help` for configuration and output-directory options.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import yaml
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import rankdata
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data import DatasetBundle, PerturbationDataset, load_dataset_bundle
from model import (
    EvidenceGuidedGraphTransformer,
    GraphCalibrationModel,
    GraphSpecification,
    LearnableEdgeWeights,
    build_graph_specification,
    compute_tf_relevance_prior,
)


# ============================================================================
# Configuration, reproducibility and output utilities
# ============================================================================


def _merge_dicts(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Config at {path} must be a mapping.")

    base_path = raw.pop("base", None)
    if base_path is None:
        return raw

    base_cfg = load_config(path.parent / base_path)
    return _merge_dicts(base_cfg, raw)


def ensure_output_dirs(config: Dict[str, Any]) -> Dict[str, Path]:
    output_root = Path(config["experiment"]["output_dir"])
    paths = {
        "root": output_root,
        "checkpoints": output_root / "checkpoints",
        "logs": output_root / "logs",
        "explanations": output_root / "explanations",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def resolve_device(device_preference: str | None = None):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to resolve the runtime device.") from exc

    if device_preference is None or device_preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    requested = torch.device(device_preference)
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


def get_device_summary(device) -> Dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"device": str(device), "torch_available": False}

    summary: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        summary["cuda_version"] = torch.version.cuda
        summary["device_count"] = torch.cuda.device_count()
        summary["device_name"] = torch.cuda.get_device_name(device.index or 0)
    return summary


def dump_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def dump_jsonl(rows: list[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# ============================================================================
# Condition-level RMSE, DAC, PCC, DES and PDS
# ============================================================================

"""Condition-level evaluation of perturbation effects against matched controls.

The rank-sum implementation caches sorted controls, because sorting the same
24,263 Adamson controls for each condition and model is needlessly expensive.
It is equivalent to scipy.stats.mannwhitneyu(method="asymptotic"), including
average ranks for ties and the usual continuity correction. No cells or genes
are subsampled during evaluation.
"""


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Return monotone BH-adjusted p-values over the complete gene panel."""
    pvalues = np.asarray(pvalues, dtype=np.float64)
    if pvalues.ndim != 1 or not np.isfinite(pvalues).all():
        raise ValueError("BH requires a finite one-dimensional p-value array.")
    if ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError("P-values must lie in [0, 1].")
    if pvalues.size == 0:
        return pvalues.copy()
    order = np.argsort(pvalues, kind="stable")
    ranked = pvalues[order] * len(pvalues) / np.arange(1, len(pvalues) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def _tie_sum(sorted_values: np.ndarray) -> float:
    boundaries = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1], True])
    counts = np.diff(boundaries).astype(np.float64)
    return float(np.sum(counts**3 - counts))


class RankSumReference:
    """Reusable two-sided Wilcoxon rank-sum test against one control pool.

    Common centering by the matched control mean leaves all comparisons and ties
    unchanged. Comparisons therefore operate on the original profiles, avoiding
    rounding-induced changes to ties when subtracting that same mean.
    """

    def __init__(self, controls: np.ndarray, *, show_progress: bool = False):
        controls = np.asarray(controls)
        if controls.ndim != 2 or min(controls.shape) == 0:
            raise ValueError("Controls must be a nonempty cells-by-genes matrix.")
        self.num_controls, self.num_genes = controls.shape
        self.control_mean = controls.mean(axis=0, dtype=np.float64)
        # Gene-major contiguous storage makes each binary search inexpensive.
        self.sorted_controls = np.array(controls.T, copy=True, order="C")
        self.control_ties = np.empty(self.num_genes, dtype=np.float64)
        iterator = tqdm(
            range(self.num_genes), desc="DES control reference", unit="gene", disable=not show_progress
        )
        for gene in iterator:
            values = self.sorted_controls[gene]
            if not np.isfinite(values).all():
                raise ValueError("Control profiles contain nonfinite values.")
            values.sort()
            self.control_ties[gene] = _tie_sum(values)

    def pvalues(self, profiles: np.ndarray) -> np.ndarray:
        """Tie-corrected asymptotic p-values; all-constant genes receive p=1."""
        profiles = np.asarray(profiles)
        if profiles.ndim != 2 or profiles.shape[1] != self.num_genes or not len(profiles):
            raise ValueError("Profiles must contain cells and match the control gene panel.")
        if not np.isfinite(profiles).all():
            raise ValueError("Profiles contain nonfinite values.")
        n = len(profiles)
        m = self.num_controls
        total = n + m
        u = np.empty(self.num_genes, dtype=np.float64)
        ties = self.control_ties.copy()
        for gene in range(self.num_genes):
            values, counts_int = np.unique(profiles[:, gene], return_counts=True)
            counts = counts_int.astype(np.float64)
            controls = self.sorted_controls[gene]
            left = np.searchsorted(controls, values, side="left")
            right = np.searchsorted(controls, values, side="right")
            control_counts = (right - left).astype(np.float64)
            u[gene] = np.sum(counts * (left + 0.5 * control_counts))
            # (c+s)^3-(c+s) = (c^3-c)+(s^3-s)+3cs(c+s).
            ties[gene] += np.sum(
                counts**3 - counts + 3 * control_counts * counts * (control_counts + counts)
            )
        variance = (n * m / 12.0) * (total + 1 - ties / (total * (total - 1)))
        valid = variance > 0
        pvalues = np.ones(self.num_genes, dtype=np.float64)
        z = (np.abs(u[valid] - n * m / 2.0) - 0.5) / np.sqrt(variance[valid])
        pvalues[valid] = np.minimum(1, 2 * ndtr(-z))
        return pvalues


def perturbation_discrimination_scores(predicted_delta: np.ndarray, observed_delta: np.ndarray) -> np.ndarray:
    """PDS with L1 distances, average tie ranks, and denominator N_pert."""
    predicted_delta = np.asarray(predicted_delta, dtype=np.float64)
    observed_delta = np.asarray(observed_delta, dtype=np.float64)
    if predicted_delta.ndim != 2 or predicted_delta.shape != observed_delta.shape:
        raise ValueError("Predicted and observed effects must have identical conditions-by-genes shapes.")
    count = len(predicted_delta)
    if count <= 1:
        return np.full(count, np.nan)
    distances = cdist(predicted_delta, observed_delta, metric="cityblock")
    ranks = rankdata(distances, method="average", axis=1)
    return 1 - (np.diag(ranks) - 1) / count


def differential_expression_score(
    true_de: np.ndarray,
    predicted_de: np.ndarray,
    predicted_delta: np.ndarray,
    gene_ids: Sequence[str],
) -> tuple[float | None, int]:
    """Recall of observed DE genes after the Methods-prescribed size cap."""
    true_de = np.asarray(true_de, dtype=bool)
    predicted_de = np.asarray(predicted_de, dtype=bool)
    predicted_delta = np.asarray(predicted_delta)
    identifiers = np.asarray(gene_ids, dtype=str)
    if not (true_de.shape == predicted_de.shape == predicted_delta.shape == identifiers.shape):
        raise ValueError("DE masks, delta and gene identifiers must align.")
    n_true = int(true_de.sum())
    if n_true == 0:
        return None, 0
    candidates = np.flatnonzero(predicted_de)
    ordering = np.lexsort((identifiers[candidates], -np.abs(predicted_delta[candidates])))
    retained = candidates[ordering[:n_true]]
    return float(true_de[retained].sum() / n_true), len(retained)


def _finite_mean(values: Sequence[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(present)) if present else None


def _mean_response_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float | None]:
    pc = predicted - predicted.mean()
    oc = observed - observed.mean()
    denominator = np.linalg.norm(pc) * np.linalg.norm(oc)
    return {
        "rmse": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "dac": float(np.mean(np.sign(predicted) == np.sign(observed))),
        "pcc": float(np.dot(pc, oc) / denominator) if denominator > 0 else None,
    }


def evaluate_predictions(
    predicted_y: np.ndarray,
    observed_y: np.ndarray,
    conditions: Sequence[str],
    control_y: np.ndarray,
    gene_ids: Sequence[str],
    show_progress: bool = True,
    reference_y: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate all five manuscript metrics, macro-averaged over conditions.

    Inputs are cell-level expression profiles in the same gene order, not deltas.
    ``reference_y`` optionally supplies the exact controls used for each prediction,
    creating a zero-response baseline without another control sorting pass. The
    baseline predicts ``y_hat=x`` and therefore includes control-sampling noise.
    The caller must pass only the fixed evaluation conditions; validation and train
    conditions must not enter the PDS candidate pool.
    """
    predicted_y = np.asarray(predicted_y)
    observed_y = np.asarray(observed_y)
    control_y = np.asarray(control_y)
    conditions_array = np.asarray(conditions, dtype=str)
    gene_ids = np.asarray(gene_ids, dtype=str)
    if predicted_y.ndim != 2 or predicted_y.shape != observed_y.shape or min(predicted_y.shape) == 0:
        raise ValueError("Predicted and observed profiles must have the same nonempty cells-by-genes shape.")
    if conditions_array.shape != (len(predicted_y),):
        raise ValueError("Exactly one condition label is required per cell.")
    if gene_ids.shape != (predicted_y.shape[1],) or len(np.unique(gene_ids)) != len(gene_ids):
        raise ValueError("Gene identifiers must be unique and match the expression columns.")
    if control_y.ndim != 2 or control_y.shape[1] != predicted_y.shape[1]:
        raise ValueError("Controls must use the same gene panel.")
    if reference_y is not None:
        reference_y = np.asarray(reference_y)
        if reference_y.shape != predicted_y.shape:
            raise ValueError("Baseline reference profiles must align with predicted profiles.")

    reference = RankSumReference(control_y, show_progress=show_progress)
    labels = np.unique(conditions_array)
    records: list[dict[str, Any]] = []
    baseline_records: list[dict[str, Any]] = []
    true_means, pred_means, baseline_means = [], [], []
    iterator = tqdm(labels, desc="Test metrics / DES", unit="condition", disable=not show_progress)
    for label in iterator:
        selected = conditions_array == label
        truth = observed_y[selected]
        prediction = predicted_y[selected]
        true_delta = truth.mean(axis=0, dtype=np.float64) - reference.control_mean
        predicted_delta = prediction.mean(axis=0, dtype=np.float64) - reference.control_mean
        true_means.append(true_delta)
        pred_means.append(predicted_delta)
        true_de = benjamini_hochberg(reference.pvalues(truth)) <= 0.05
        predicted_de = benjamini_hochberg(reference.pvalues(prediction)) <= 0.05
        des, n_retained = differential_expression_score(true_de, predicted_de, predicted_delta, gene_ids)
        record = {
            "condition": str(label),
            "n_cells": int(selected.sum()),
            **_mean_response_metrics(predicted_delta, true_delta),
            "des": des,
            "n_true_de": int(true_de.sum()),
            "n_pred_de": int(predicted_de.sum()),
            "n_retained_pred_de": n_retained,
        }
        records.append(record)
        if reference_y is not None:
            baseline = reference_y[selected]
            baseline_delta = baseline.mean(axis=0, dtype=np.float64) - reference.control_mean
            baseline_means.append(baseline_delta)
            baseline_de = benjamini_hochberg(reference.pvalues(baseline)) <= 0.05
            baseline_des, baseline_retained = differential_expression_score(
                true_de, baseline_de, baseline_delta, gene_ids
            )
            baseline_records.append(
                {
                    "condition": str(label),
                    "n_cells": int(selected.sum()),
                    **_mean_response_metrics(baseline_delta, true_delta),
                    "des": baseline_des,
                    "n_true_de": int(true_de.sum()),
                    "n_pred_de": int(baseline_de.sum()),
                    "n_retained_pred_de": baseline_retained,
                }
            )

    def summarize(rows: list[dict[str, Any]], means: list[np.ndarray]) -> dict[str, Any]:
        pds = perturbation_discrimination_scores(np.asarray(means), np.asarray(true_means))
        for row, score in zip(rows, pds):
            row["pds"] = float(score) if np.isfinite(score) else None
        return {
            "macro": {
                metric: _finite_mean([row[metric] for row in rows])
                for metric in ("rmse", "dac", "pcc", "des", "pds")
            },
            "valid_conditions": {
                metric: sum(row[metric] is not None for row in rows)
                for metric in ("rmse", "dac", "pcc", "des", "pds")
            },
            "per_condition": rows,
        }

    result = summarize(records, pred_means)
    result["protocol"] = {
        "aggregation": "unweighted mean across evaluated perturbation conditions",
        "num_cells": len(predicted_y),
        "num_genes": len(gene_ids),
        "num_controls": len(control_y),
        "num_conditions": len(labels),
        "condition_order": labels.tolist(),
        "effects": "condition mean expression minus matched full control mean",
        "de_test": "two-sided Wilcoxon rank-sum (Mann-Whitney U), asymptotic normal, tie and continuity corrected",
        "de_centering": "common matched control mean; rank-invariant translation evaluated without subtraction",
        "multiple_testing": "Benjamini-Hochberg across all evaluated genes separately per condition and profile source",
        "fdr": 0.05,
        "des_selection": "at most n_true_de significant predicted genes, descending absolute mean effect, gene ID tie break",
        "pds": "L1 distances to all evaluated observed condition means, average tie ranks, 1-(rank-1)/N",
        "undefined_metrics": "null PCC for constant profiles; null DES without observed DE; null PDS for fewer than two conditions; excluded from macro means",
        "subsampling": "none",
    }
    if reference_y is not None:
        result["baseline"] = summarize(baseline_records, baseline_means)
        result["baseline"][
            "description"
        ] = "Zero response: predicted y is the same sampled reference control x used by the model."
    return result


# ============================================================================
# Readable top-edge summaries; full mediator arrays are saved separately
# ============================================================================


def _top_edges(
    values: torch.Tensor,
    edge_index: torch.Tensor,
    source_names: List[str],
    target_names: List[str],
    topn: int,
    frame=None,
) -> List[Dict[str, float | str]]:
    if values.numel() == 0:
        return []
    topn = min(topn, values.shape[0])
    top_values, top_idx = torch.topk(values, k=topn)
    edges = []
    for score, idx in zip(top_values.tolist(), top_idx.tolist()):
        if score <= 0:
            continue
        src = source_names[int(edge_index[0, idx])]
        dst = target_names[int(edge_index[1, idx])]
        record = {"src": src, "dst": dst, "score": float(score), "computational_edge_index": int(idx)}
        if frame is not None:
            for key in ("edge_id", "source_node_id", "target_node_id", "evidence_score"):
                if key in frame.columns:
                    value = frame.iloc[idx][key]
                    record[key] = float(value) if key == "evidence_score" else str(value)
        edges.append(record)
    return edges


def build_sample_explanations(
    bundle: DatasetBundle,
    graph: GraphSpecification,
    sample_indices: torch.Tensor,
    tg_selected: torch.Tensor,
    gp_selected: torch.Tensor,
    topn: int,
) -> List[Dict[str, object]]:
    tg_edges = graph.relations["tg"].index.detach().cpu()
    gp_edges = graph.relations["gp"].index.detach().cpu()
    sample_records = []
    for row_idx, sample_idx in enumerate(sample_indices.tolist()):
        sample_records.append(
            {
                "sample_id": bundle.sample_ids[sample_idx],
                "condition": bundle.conditions[sample_idx],
                "perturbed_genes": bundle.perturbed_gene_lists[sample_idx],
                "tf_gene_edges": _top_edges(
                    tg_selected[row_idx].detach().cpu(),
                    tg_edges,
                    bundle.gene_names,
                    bundle.gene_names,
                    topn=topn,
                    frame=bundle.edge_frames["tg"],
                ),
                "gene_pathway_edges": _top_edges(
                    gp_selected[row_idx].detach().cpu(),
                    gp_edges,
                    bundle.gene_names,
                    bundle.pathway_names,
                    topn=topn,
                    frame=bundle.edge_frames["gp"],
                ),
            }
        )
    return sample_records


def aggregate_explanations(sample_records: List[Dict[str, object]], topn: int) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: Dict[str, int] = defaultdict(int)

    for record in sample_records:
        condition = str(record["condition"])
        counts[condition] += 1
        for edge in record["tf_gene_edges"]:
            edge_key = f"tg::{edge['src']}->{edge['dst']}"
            grouped[condition][edge_key] += float(edge["score"])
        for edge in record["gene_pathway_edges"]:
            edge_key = f"gp::{edge['src']}->{edge['dst']}"
            grouped[condition][edge_key] += float(edge["score"])

    aggregated = []
    for condition, edge_scores in grouped.items():
        normalized = []
        for edge_key, total_score in edge_scores.items():
            relation, edge = edge_key.split("::", maxsplit=1)
            src, dst = edge.split("->", maxsplit=1)
            normalized.append(
                {
                    "relation": relation,
                    "src": src,
                    "dst": dst,
                    "score": total_score / max(counts[condition], 1),
                }
            )
        normalized.sort(key=lambda item: item["score"], reverse=True)
        aggregated.append(
            {
                "condition": condition,
                "num_samples": counts[condition],
                "edges": normalized[:topn],
            }
        )
    aggregated.sort(key=lambda item: item["condition"])
    return aggregated


# ============================================================================
# Calibration, paired perturbation training and held-out evaluation
# ============================================================================


def _collate_batch(batch):
    return {
        k: torch.as_tensor(
            np.stack([b[k] for b in batch]), dtype=torch.long if k == "index" else torch.float32
        )
        for k in batch[0]
    }


def _build_loader(bundle, indices, batch_size, shuffle, pin_memory=False, num_workers=0):
    return DataLoader(
        PerturbationDataset(bundle, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        collate_fn=_collate_batch,
        pin_memory=pin_memory,
        num_workers=num_workers,
    )


def _random_mask_like(x, mask_ratio, generator=None, measured=None):
    mask = torch.rand(x.shape, device=x.device, generator=generator) < mask_ratio
    if measured is not None:
        mask[:, measured:] = False
    mask[:, 0] |= ~mask.any(dim=1)
    return mask


def paired_forward(model, x, z):
    """Replay stochastic masks; remove active mediators before counterfactual reselection."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
    output = model(x, z, return_subgraph=True)
    blocked = {k: output[k + "_selected"].detach() > 0 for k in ("tg", "gp")}
    after_cpu = torch.get_rng_state()
    after_cuda = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
    torch.set_rng_state(cpu)
    if x.is_cuda:
        torch.cuda.set_rng_state(cuda, x.device)
    ablated = model(x, z, blocked_mediator_masks=blocked, return_subgraph=False)
    torch.set_rng_state(after_cpu)
    if x.is_cuda:
        torch.cuda.set_rng_state(after_cuda, x.device)
    return output, ablated


def faithfulness_loss(prediction, counterfactual, target, gamma, lambda_nec):
    error = prediction - target
    sufficiency = error.square().sum(dim=1).mean()
    necessity = torch.relu(
        gamma
        + torch.linalg.vector_norm(error, dim=1)
        - torch.linalg.vector_norm(counterfactual - target, dim=1)
    ).mean()
    return sufficiency + lambda_nec * necessity, sufficiency, necessity


class ExperimentRunner:
    def __init__(self, config):
        self.config = config
        self.seed = int(config["training"]["seed"])
        set_seed(self.seed)
        torch.set_num_threads(int(config["training"].get("cpu_threads", 4)))
        self.device = resolve_device(str(config["training"].get("device", "auto")))
        self.show_progress = config["training"].get("show_progress", True)
        self.pin_memory = self.device.type == "cuda" and config["training"].get("pin_memory", True)
        self.num_workers = int(config["training"].get("num_workers", 0))
        self.output_dirs = ensure_output_dirs(config)
        self.device_summary = get_device_summary(self.device)
        self.started = time.time()
        self.resume = config["training"].get("resume", False)
        self.amp = config["training"].get("amp", False) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        dump_json(config, self.output_dirs["logs"] / "resolved_config.json")

    def _bar(self, iterable, desc):
        return tqdm(
            iterable,
            desc=desc,
            disable=not self.show_progress,
            mininterval=2,
            dynamic_ncols=True,
            unit="batch",
        )

    def _status(self, stage, **fields):
        dump_json(
            dict(stage=stage, elapsed_seconds=time.time() - self.started, **fields),
            self.output_dirs["logs"] / "status.json",
        )

    def _history(self, name, record):
        with (self.output_dirs["logs"] / (name + ".jsonl")).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        tqdm.write(json.dumps(dict(stage=name, **record)))

    def _loader(self, bundle, indices, batch_size, shuffle=False):
        return _build_loader(bundle, indices, batch_size, shuffle, self.pin_memory, self.num_workers)

    def _batch(self, batch):
        return tuple(batch[k].to(self.device, non_blocking=self.pin_memory) for k in ("x", "y", "z"))

    def _step(self, loss, model, optimizer):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(self.config["training"].get("grad_clip", 10))
        )
        self.scaler.step(optimizer)
        self.scaler.update()
        if hasattr(model, "edge_weights") and hasattr(model.edge_weights, "project_"):
            model.edge_weights.project_()

    @staticmethod
    def _check(saved, bundle):
        # Only the location of the review snapshot changed. Keep the content
        # digest and all other split, pairing and evidence checks strict.
        manifest = saved.get("representation_manifest") or {}
        reviews = manifest.get("sources", {}).get("reviews", {})
        if reviews.get("path") == "evidence space/edge evidence/reviewed_evidence.jsonl.gz":
            manifest = deepcopy(manifest)
            manifest["sources"]["reviews"][
                "path"
            ] = "evidence space/edge evidence/studies/reviewed_evidence.jsonl.gz"
        if manifest != bundle.representation_manifest:
            raise ValueError("Checkpoint evidence manifest differs from dataset")

    def run(self, bundle):
        self._status("building_graph")
        self.measured = bundle.measured
        graph = build_graph_specification(bundle, self.device)
        weights, calibration = self._run_calibration(bundle, graph)
        predictor, training = self._run_perturbation_training(bundle, graph, weights)
        evaluation, explanations = self._test(bundle, predictor)
        summary = dict(
            model=predictor.model_name,
            system=self.device_summary,
            calibration=calibration,
            training=training,
            evaluation=evaluation,
            explanations=explanations,
            elapsed_seconds=time.time() - self.started,
        )
        dump_json(summary, self.output_dirs["logs"] / "summary.json")
        self._status("complete")
        return summary

    def _run_calibration(self, bundle, graph):
        cfg = self.config["training"]["calibration"]
        checkpoint = self.output_dirs["checkpoints"] / "graph_calibration.pt"
        if self.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
            self._check(saved, bundle)
            # Provisional best weights do not certify completed calibration.
            downstream = (self.output_dirs["checkpoints"] / "training_latest.pt").exists()
            completed = (self.output_dirs["logs"] / "summary.json").exists()
            if saved.get("complete", False) or downstream or completed:
                return saved["edge_weights"], saved["metrics"]
        controls = np.random.default_rng(self.seed).permutation(bundle.control_indices())
        nval = max(1, round(len(controls) * float(cfg.get("val_fraction", 0.1))))
        ti, vi = np.sort(controls[nval:]), np.sort(controls[:nval])
        np.savez(self.output_dirs["logs"] / "control_split.npz", train=ti, val=vi)
        self._status("tf_relevance_prior", train_controls=len(ti), val_controls=len(vi))
        tg = bundle.edge_indices["tg"]
        measured_edges = (tg < bundle.measured).all(axis=0)
        q, details = compute_tf_relevance_prior(
            bundle.x_rows(ti)[:, : bundle.measured],
            tg[:, measured_edges],
            bundle.measured,
            alpha=float(cfg.get("ridge_alpha", 1)),
            n_estimators=int(cfg.get("ridge_estimators", 10)),
            seed=self.seed,
            show_progress=self.show_progress,
            return_details=True,
            device=str(self.device),
        )
        # Input-only nodes cannot supply an observed TF coefficient.
        details["tg_edge_indices"] = np.flatnonzero(measured_edges)
        aligned = np.full(tg.shape[1], np.nan, dtype=np.float32)
        aligned[measured_edges] = q
        q = aligned
        np.save(self.output_dirs["checkpoints"] / "q_tg_prior.npy", q)
        torch.save(details, self.output_dirs["checkpoints"] / "ridge_details.pt")
        edges = LearnableEdgeWeights(graph).to(self.device)
        model = GraphCalibrationModel(
            graph, edges, torch.as_tensor(q, device=self.device), self.config["model"]
        ).to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0))
        )
        train, val = self._loader(bundle, ti, int(cfg["batch_size"]), True), self._loader(
            bundle, vi, int(cfg["batch_size"])
        )
        best, patience = float("inf"), 0
        for epoch in range(1, int(cfg["epochs"]) + 1):
            model.train()
            total, count = 0.0, 0
            bar = self._bar(train, f"Calibration train {epoch}/{cfg['epochs']}")
            for step, batch in enumerate(bar, 1):
                x, _, _ = self._batch(batch)
                mask = _random_mask_like(x, float(cfg["mask_ratio"]), measured=self.measured)
                with torch.autocast(self.device.type, enabled=self.amp):
                    output = model(x, mask=mask)
                    rec = (output["x_hat"].float() - x).square()[mask].mean()
                    loss = rec + model.graph_regularization()
                self._step(loss, model, optimizer)
                total += rec.item() * int(mask.sum())
                count += int(mask.sum())
                if step % 25 == 0 or step == len(train):
                    bar.set_postfix(rec=f"{total/count:.5f}")
                    self._status(
                        "calibration", epoch=epoch, batch=step, batches=len(train), train_rec=total / count
                    )
            model.eval()
            vs, vn = 0.0, 0
            generator = torch.Generator(device=self.device).manual_seed(self.seed + 109)
            with torch.no_grad():
                for batch in self._bar(val, f"Calibration validation {epoch}"):
                    x, _, _ = self._batch(batch)
                    mask = _random_mask_like(x, float(cfg["mask_ratio"]), generator, self.measured)
                    with torch.autocast(self.device.type, enabled=self.amp):
                        output = model(x, mask=mask)
                    vs += (output["x_hat"].float() - x).square()[mask].sum().item()
                    vn += int(mask.sum())
            score = vs / vn
            self._history("calibration", dict(epoch=epoch, train_rec_mse=total / count, val_rec_mse=score))
            if score < best - float(cfg.get("min_delta", 0)):
                best, patience = score, 0
                torch.save(
                    dict(
                        edge_weights={k: v.cpu() for k, v in edges.detached().items()},
                        model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        config=self.config,
                        representation_manifest=bundle.representation_manifest,
                        metrics=dict(
                            best_epoch=epoch,
                            val_rec_mse=best,
                            train_control_cells=len(ti),
                            val_control_cells=len(vi),
                        ),
                    ),
                    checkpoint,
                )
            else:
                patience += 1
            if patience >= int(cfg.get("early_stop_patience", 5)):
                break
        saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
        saved["metrics"]["epochs_completed"] = epoch
        saved["complete"] = True
        torch.save(saved, checkpoint)
        return saved["edge_weights"], saved["metrics"]

    def _run_perturbation_training(self, bundle, graph, weights):
        cfg = self.config["training"]["perturbation"]
        checkpoint = self.output_dirs["checkpoints"] / "perttrace.pt"
        latest = self.output_dirs["checkpoints"] / "training_latest.pt"
        model = EvidenceGuidedGraphTransformer(graph, self.config["model"], weights).to(self.device)
        ti, vi = (bundle.perturbation_indices(s) for s in ("train", "val"))
        train, val = self._loader(bundle, ti, int(cfg["batch_size"]), True), self._loader(
            bundle, vi, int(cfg["batch_size"])
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0))
        )
        best, patience, start = float("inf"), 0, 1
        if self.resume and latest.exists():
            state = torch.load(latest, map_location=self.device, weights_only=False)
            self._check(state, bundle)
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer"])
            best, patience, start = state["best"], state["patience"], state["epoch"] + 1
            torch.set_rng_state(state["cpu_rng"].cpu())
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
            self.scaler.load_state_dict(state["scaler"])
        epoch = start - 1
        for epoch in range(start, int(cfg["epochs"]) + 1):
            if patience >= int(cfg["early_stop_patience"]):
                epoch -= 1
                break
            model.train()
            totals, count = np.zeros(3), 0
            bar = self._bar(train, f"Perturbation train {epoch}/{cfg['epochs']}")
            for step, batch in enumerate(bar, 1):
                x, y, z = self._batch(batch)
                with torch.autocast(self.device.type, enabled=self.amp):
                    output, ablated = paired_forward(model, x, z)
                    loss, suf, nec = faithfulness_loss(
                        output["delta_hat"][:, : self.measured].float(),
                        ablated["delta_hat"][:, : self.measured].float(),
                        (y - x)[:, : self.measured],
                        float(cfg["gamma"]),
                        float(cfg["lambda_nec"]),
                    )
                self._step(loss, model, optimizer)
                totals += np.array([loss.item(), suf.item(), nec.item()]) * len(x)
                count += len(x)
                if step % 25 == 0 or step == len(train):
                    bar.set_postfix(mse=f"{totals[1]/count/self.measured:.5f}", nec=f"{totals[2]/count:.4f}")
                    self._status(
                        "perturbation_training",
                        epoch=epoch,
                        batch=step,
                        batches=len(train),
                        train_mse=totals[1] / count / self.measured,
                    )
            score = self._evaluate_loader(model, val, f"Validation {epoch}")["mse"]
            self._history(
                "training",
                dict(
                    epoch=epoch,
                    loss=totals[0] / count,
                    train_mse=totals[1] / count / self.measured,
                    necessity=totals[2] / count,
                    val_mse=score,
                ),
            )
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation response error")
            if score < best - float(cfg.get("min_delta", 0)):
                best, patience = score, 0
                torch.save(
                    dict(
                        model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        graph_weights={k: v.cpu() for k, v in weights.items()},
                        config=self.config,
                        representation_manifest=bundle.representation_manifest,
                        metrics=dict(best_epoch=epoch, val_mse=best),
                    ),
                    checkpoint,
                )
            else:
                patience += 1
            torch.save(
                dict(
                    model_state=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    epoch=epoch,
                    best=best,
                    patience=patience,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
                    scaler=self.scaler.state_dict(),
                    representation_manifest=bundle.representation_manifest,
                ),
                latest,
            )
        saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
        model.load_state_dict(saved["model_state"])
        model.train()  # Invalidate static inference projections from the last validation.
        model.eval()
        return model, dict(saved["metrics"], epochs_completed=epoch, train_cells=len(ti), val_cells=len(vi))

    def _evaluate_loader(self, model, loader, desc="Evaluate"):
        model.eval()
        squared, absolute, count = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in self._bar(loader, desc):
                x, y, z = self._batch(batch)
                with torch.autocast(self.device.type, enabled=self.amp):
                    output = model(x, z, return_subgraph=False)
                error = (output["delta_hat"].float() - (y - x))[:, : self.measured]
                squared += error.square().sum().item()
                absolute += error.abs().sum().item()
                count += error.numel()
        return dict(mse=squared / count, mae=absolute / count)

    def _test(self, bundle, model):
        self._status("testing")
        indices = bundle.perturbation_indices("test")
        loader = self._loader(bundle, indices, int(self.config["training"]["perturbation"]["batch_size"]))
        predicted = np.lib.format.open_memmap(
            self.output_dirs["root"] / "test_predicted_y.npy",
            mode="w+",
            dtype="float32",
            shape=(len(indices), self.measured),
        )
        np.save(self.output_dirs["root"] / "test_indices.npy", indices)
        outdir = self.output_dirs["explanations"]
        active = outdir / "active_mediators"
        active.mkdir(exist_ok=True)
        records = []
        offset, squared, absolute, nec = 0, 0.0, 0.0, 0.0
        model.eval()
        with torch.no_grad():
            for step, batch in enumerate(self._bar(loader, "Test prediction + mediator deletion")):
                x, y, z = self._batch(batch)
                with torch.autocast(self.device.type, enabled=self.amp):
                    output, ablated = paired_forward(model, x, z)
                x, y = x[:, : self.measured], y[:, : self.measured]
                pred = output["delta_hat"][:, : self.measured].float()
                predicted[offset : offset + len(x)] = (x + pred).cpu().numpy()
                error = pred - (y - x)
                squared += error.square().sum().item()
                absolute += error.abs().sum().item()
                nec += (
                    (
                        torch.linalg.vector_norm(
                            ablated["delta_hat"][:, : self.measured].float() - (y - x), dim=1
                        )
                        - torch.linalg.vector_norm(error, dim=1)
                    )
                    .sum()
                    .item()
                )
                selected = {k: output[k + "_selected"].float().cpu() for k in ("tg", "gp")}
                for name, values in selected.items():
                    sparse.save_npz(active / f"{step:05d}_{name}.npz", sparse.csr_matrix(values.numpy()))
                np.save(active / f"{step:05d}_sample_indices.npy", batch["index"].numpy())
                records.extend(
                    build_sample_explanations(
                        bundle,
                        model.graph,
                        batch["index"],
                        selected["tg"],
                        selected["gp"],
                        int(self.config["explanations"]["top_edges_per_sample"]),
                    )
                )
                offset += len(x)
                if step % 25 == 0:
                    self._status("testing", cells_completed=offset, cells_total=len(indices))
        predicted.flush()
        dump_jsonl(records, outdir / "sample_level.jsonl")
        aggregated = aggregate_explanations(
            records, int(self.config["explanations"]["top_edges_per_condition"])
        )
        dump_json(dict(conditions=aggregated), outdir / "perturbation_level.json")
        dump_json(
            dict(
                full_mediators="active_mediators/*.npz",
                column_order=str(bundle.root / "edges_{tg,gp}.csv"),
                supporting_computation="All gg, pp, reverse gp edges and residual/static paths retained in checkpoint",
                node_claim_lineage=bundle.representation_manifest.get("node_feature_lineage"),
                edge_cards=bundle.representation_manifest.get("edge_card_index"),
                representation_manifest=bundle.representation_manifest,
            ),
            outdir / "provenance.json",
        )
        self._status("evaluation_metrics")
        metrics = evaluate_predictions(
            predicted_y=predicted,
            observed_y=np.asarray(bundle.y[indices, : self.measured]),
            conditions=np.asarray(bundle.conditions)[indices],
            control_y=bundle.x_rows(bundle.control_indices())[:, : self.measured],
            gene_ids=bundle.gene_names[: self.measured],
            show_progress=self.show_progress,
            reference_y=np.asarray(bundle.x[indices, : self.measured]),
        )
        if self.config["training"].get("smoke_test"):
            metrics["protocol"]["subsampling"] = "smoke test only, not a benchmark"
        metrics.update(
            cell_mse=squared / (len(indices) * self.measured),
            cell_mae=absolute / (len(indices) * self.measured),
            mean_mediator_deletion_l2_error_increase=nec / len(indices),
        )
        dump_json(metrics, self.output_dirs["logs"] / "test_metrics.json")
        return metrics, dict(
            test_cells=len(indices), conditions=len(aggregated), all_active_mediators_saved=True
        )


# ============================================================================
# Command-line entry point
# ============================================================================


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return self.console.isatty()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PertTRACE.")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.yaml")),
        help="YAML configuration; relative data/output paths are based on this file.",
    )
    parser.add_argument("--data-dir", help="Override the processed DatasetBundle directory.")
    parser.add_argument(
        "--expression-dir", help="Optional separate directory containing aligned x.npy and y.npy."
    )
    parser.add_argument("--output-dir", help="Override the experiment output directory.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="One epoch per stage on a small real subset. For pipeline checks only.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume completed calibration and the last training epoch."
    )
    parser.add_argument("--device", help="Override the configured device, e.g. cpu, cuda or cuda:0.")
    return parser.parse_args(argv)


def resolve_run_config(args) -> dict:
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    name = config["model"].setdefault("name", EvidenceGuidedGraphTransformer.model_name)
    if name != EvidenceGuidedGraphTransformer.model_name:
        raise ValueError(f"Unknown predictor: {name}")
    base = config_path.parent

    def resolve_path(value):
        path = Path(value).expanduser()
        return str((base / path).resolve() if not path.is_absolute() else path.resolve())

    data = config.setdefault("data", {})
    if args.data_dir:
        data["root"] = args.data_dir
        data.pop("expression_root", None)
    if args.expression_dir:
        data["expression_root"] = args.expression_dir
    if not data.get("root"):
        raise ValueError("Provide data.root in the configuration or --data-dir.")
    data["root"] = resolve_path(data["root"])
    if data.get("expression_root"):
        data["expression_root"] = resolve_path(data["expression_root"])
    experiment = config.setdefault("experiment", {})
    experiment["output_dir"] = resolve_path(args.output_dir or experiment.get("output_dir", "runs/adamson"))
    training = config.setdefault("training", {})
    training["resume"] = bool(args.resume)
    if args.smoke_test:
        if not args.output_dir:
            experiment["output_dir"] = resolve_path("runs/smoke")
        training.update(smoke_test=True, show_progress=False)
        training["calibration"].update(epochs=1, batch_size=4, ridge_estimators=1)
        training["perturbation"].update(epochs=1, batch_size=4)
    if args.device:
        training["device"] = args.device
    return config


def smoke_subset(bundle):
    """Keep the real graph and split membership. Save the original row order."""
    rows = []
    labels = np.asarray(bundle.conditions)
    for split, per_condition in (("train", 4), ("val", 4), ("test", 32)):
        indices = bundle.perturbation_indices(split)
        for label in np.unique(labels[indices])[:2]:
            rows.extend(indices[labels[indices] == label][:per_condition])
    refs = np.load(bundle.root / "reference_control_indices.npy")
    selected = np.unique(np.r_[bundle.control_indices()[:32], rows, refs[rows]])
    for field in ("x", "y", "split", "is_control"):
        setattr(bundle, field, getattr(bundle, field)[selected])
    for field in ("sample_ids", "conditions", "perturbed_gene_lists", "perturbed_gene_indices"):
        values = getattr(bundle, field)
        setattr(bundle, field, [values[i] for i in selected])
    bundle.representation_manifest = dict(
        bundle.representation_manifest, smoke_test=True, source_bundle_rows=selected.tolist()
    )


def main(argv=None) -> None:
    args = parse_args(argv)
    config = resolve_run_config(args)
    output_root = Path(config["experiment"]["output_dir"])
    if not args.resume and any(
        (output_root / name).exists()
        for name in (
            "checkpoints/graph_calibration.pt",
            "checkpoints/training_latest.pt",
            "logs/summary.json",
        )
    ):
        raise FileExistsError(
            "Experiment checkpoints already exist. Use --resume or --output-dir with a fresh directory."
        )
    # Check the data contract before creating experiment outputs.
    bundle = load_dataset_bundle(config["data"]["root"], config["data"].get("expression_root"))
    if args.smoke_test:
        smoke_subset(bundle)
    for split in ("train", "val", "test"):
        if not len(bundle.perturbation_indices(split)):
            raise ValueError(f"The processed dataset has no perturbed cells in the {split!r} partition.")
    if len(bundle.control_indices()) < 3:
        raise ValueError("At least three control cells are needed for calibration training and validation.")
    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with (log_dir / "console.log").open("a", encoding="utf-8") as log:
        sys.stdout, sys.stderr = Tee(original_stdout, log), Tee(original_stderr, log)
        runner = None
        try:
            runner = ExperimentRunner(config)
            print(f"Using device: {runner.device_summary}")
            summary = runner.run(bundle)
            print("Training finished.")
            print(json.dumps(summary, indent=2))
        except Exception as exc:
            if runner is not None:
                runner._status("failed", error=repr(exc))
            raise
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr


if __name__ == "__main__":
    main()
