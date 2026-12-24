"""PertTRACE: Evidence-guided Graph Transformer.

The predictor and control-cell calibration share the same four-stage mediated
propagation architecture. Both use biological pruning for L2 and L3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from data import DatasetBundle


# ============================================================================
# Sparse operators and receiver-specific mediator selection
# ============================================================================


def build_mlp(
    input_dim: int, hidden_dims: Iterable[int], output_dim: int, dropout: float = 0.0
) -> nn.Sequential:
    layers = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend([nn.Linear(previous, width), nn.GELU()])
        if dropout:
            layers.append(nn.Dropout(dropout))
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


def scatter_sum(messages: torch.Tensor, dst_index: torch.Tensor, output_size: int) -> torch.Tensor:
    result = messages.new_zeros((messages.shape[0], output_size, messages.shape[-1]))
    return result.index_add(1, dst_index, messages)


def incoming_edge_layout(dst_index: torch.Tensor, num_targets: int) -> torch.Tensor:
    """Padded incoming-edge IDs, computed once per topology; -1 is padding."""
    counts = torch.bincount(dst_index, minlength=num_targets)
    width = int(counts.max().item()) if counts.numel() else 0
    layout = torch.full((num_targets, width), -1, dtype=torch.long, device=dst_index.device)
    if dst_index.numel():
        order = torch.argsort(dst_index, stable=True)
        offsets = counts.cumsum(0) - counts
        slots = torch.arange(order.numel(), device=order.device) - offsets[dst_index[order]]
        layout[dst_index[order], slots] = order
    return layout


def biological_pruning(
    scores: torch.Tensor,
    dst_index: torch.Tensor,
    num_targets: int,
    threshold: float,
    topk: int,
    layout: torch.Tensor | None = None,
) -> torch.Tensor:
    """Biological pruning retains up to top-k coefficients above or at the threshold per receiver.

    Blocked edges must have score -inf before this call. Autograd follows only
    retained values, treating discrete selection as fixed in the backward pass.
    """
    if scores.numel() == 0 or topk <= 0:
        return torch.zeros_like(scores)
    if layout is None:
        layout = incoming_edge_layout(dst_index, num_targets)
    k = min(topk, layout.shape[1])
    if not k:
        return torch.zeros_like(scores)
    padded = torch.cat((scores, scores.new_full((scores.shape[0], 1), float("-inf"))), dim=1)
    safe_ids = torch.where(layout >= 0, layout, scores.shape[1])
    local = padded[:, safe_ids]
    values, slots = torch.topk(local, k, dim=-1)
    edge_ids = safe_ids.unsqueeze(0).expand(scores.shape[0], -1, -1).gather(-1, slots)
    values = torch.where((values >= threshold) & torch.isfinite(values), values, 0.0)
    result = scores.new_zeros((scores.shape[0], scores.shape[1] + 1))
    result.scatter_add_(1, edge_ids.flatten(1), values.flatten(1))
    return result[:, :-1]


class _EdgeDot(torch.autograd.Function):
    """Edge-wise dots with bounded temporary memory in forward and backward."""

    @staticmethod
    def forward(ctx, query, key, src, dst, chunk_size):
        result = query.new_empty((query.shape[0], src.numel()))
        for start in range(0, src.numel(), chunk_size):
            stop = min(start + chunk_size, src.numel())
            result[:, start:stop] = (query[:, dst[start:stop]] * key[:, src[start:stop]]).sum(-1)
        ctx.save_for_backward(query, key, src, dst)
        ctx.chunk_size = chunk_size
        return result

    @staticmethod
    def backward(ctx, grad):
        query, key, src, dst = ctx.saved_tensors
        dq, dk = torch.zeros_like(query), torch.zeros_like(key)
        for start in range(0, src.numel(), ctx.chunk_size):
            stop = min(start + ctx.chunk_size, src.numel())
            ds, ss, weight = dst[start:stop], src[start:stop], grad[:, start:stop, None]
            dq.index_add_(1, ds, key[:, ss] * weight)
            dk.index_add_(1, ss, query[:, ds] * weight)
        return dq, dk, None, None, None


def edge_dot(query, key, edge_index, chunk_size=16384):
    return _EdgeDot.apply(query, key, edge_index[0], edge_index[1], chunk_size)


def _sparse_aggregate_forward(
    states: torch.Tensor, edge_index: torch.Tensor, weights: torch.Tensor, num_targets: int
) -> torch.Tensor:
    """Sparse aggregation without a dense batch x edge x hidden buffer."""
    batch, sources, hidden = states.shape
    if edge_index.shape[1] == 0:
        return states.new_zeros((batch, num_targets, hidden))
    if weights.ndim == 1:
        matrix = torch.sparse_coo_tensor(
            edge_index.flip(0), weights, (num_targets, sources), device=states.device
        )
        flattened = states.permute(1, 0, 2).reshape(sources, batch * hidden)
        result = torch.sparse.mm(matrix, flattened)
        return result.reshape(num_targets, batch, hidden).permute(1, 0, 2)
    # Zeros have no gradient under the fixed discrete-selection convention.
    active = weights.detach().nonzero(as_tuple=False)
    b, e = active[:, 0], active[:, 1]
    indices = torch.stack((b * num_targets + edge_index[1, e], b * sources + edge_index[0, e]))
    matrix = torch.sparse_coo_tensor(
        indices, weights[b, e], (batch * num_targets, batch * sources), device=states.device
    )
    return torch.sparse.mm(matrix, states.reshape(batch * sources, hidden)).reshape(
        batch, num_targets, hidden
    )


class _SparseAggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, edge_index, weights, num_targets):
        ctx.save_for_backward(states, edge_index, weights)
        return _sparse_aggregate_forward(states, edge_index, weights, num_targets)

    @staticmethod
    def backward(ctx, grad):
        states, edges, weights = ctx.saved_tensors
        grad_states = (
            _sparse_aggregate_forward(grad, edges.flip(0), weights, states.shape[1])
            if ctx.needs_input_grad[0]
            else None
        )
        grad_weights = torch.zeros_like(weights) if ctx.needs_input_grad[2] else None
        if grad_weights is None:
            return grad_states, None, None, None
        if weights.ndim == 1:
            for start in range(0, edges.shape[1], 8192):
                stop = min(start + 8192, edges.shape[1])
                grad_weights[start:stop] = (
                    states[:, edges[0, start:stop]] * grad[:, edges[1, start:stop]]
                ).sum(dim=(0, 2))
        else:
            active = weights.nonzero(as_tuple=False)
            for start in range(0, len(active), 65536):
                b, e = active[start : start + 65536].unbind(1)
                grad_weights[b, e] = (states[b, edges[0, e]] * grad[b, edges[1, e]]).sum(-1)
        return grad_states, None, grad_weights, None


def sparse_aggregate(
    states: torch.Tensor, edge_index: torch.Tensor, weights: torch.Tensor, num_targets: int
) -> torch.Tensor:
    """Sparse sums with bounded gradient memory, including trainable edge weights."""
    return _SparseAggregate.apply(states, edge_index, weights, num_targets)


# ============================================================================
# Typed graph, compiled node features and calibrated edge weights
# ============================================================================


@dataclass
class RelationEdges:
    name: str
    source_type: str
    target_type: str
    index: torch.LongTensor

    @property
    def num_edges(self) -> int:
        return int(self.index.shape[1])


@dataclass
class GraphSpecification:
    gene_names: List[str]
    pathway_names: List[str]
    gene_metadata: torch.FloatTensor
    pathway_metadata: torch.FloatTensor
    gene_feature_ids: List[str]
    pathway_feature_ids: List[str]
    representation_manifest: Dict[str, Any]
    relations: Dict[str, RelationEdges]
    edge_evidence: Dict[str, torch.Tensor] | None = None
    tf_mask: torch.Tensor | None = None
    gene_applicability: torch.Tensor | None = None
    pathway_applicability: torch.Tensor | None = None

    @property
    def num_genes(self) -> int:
        return len(self.gene_names)

    @property
    def num_pathways(self) -> int:
        return len(self.pathway_names)

    @property
    def gene_meta_dim(self) -> int:
        return int(self.gene_metadata.shape[1])

    @property
    def pathway_meta_dim(self) -> int:
        return int(self.pathway_metadata.shape[1])


def build_graph_specification(bundle: DatasetBundle, device: torch.device | str) -> GraphSpecification:
    def to_tensor(value):
        if sparse.issparse(value):
            coo = value.tocoo()
            return torch.sparse_coo_tensor(
                np.stack([coo.row, coo.col]),
                coo.data,
                coo.shape,
                dtype=torch.float32,
                device=device,
            ).coalesce()
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    relations = {
        name: RelationEdges(
            name=name,
            source_type="gene" if name in {"gg", "tg", "gp"} else "pathway",
            target_type="gene" if name in {"gg", "tg"} else "pathway",
            index=torch.as_tensor(edge_index, dtype=torch.long, device=device),
        )
        for name, edge_index in bundle.edge_indices.items()
    }
    return GraphSpecification(
        gene_names=bundle.gene_names,
        pathway_names=bundle.pathway_names,
        gene_metadata=to_tensor(bundle.gene_metadata),
        pathway_metadata=to_tensor(bundle.pathway_metadata),
        gene_feature_ids=bundle.gene_feature_ids,
        pathway_feature_ids=bundle.pathway_feature_ids,
        representation_manifest=bundle.representation_manifest,
        relations=relations,
        edge_evidence={
            name: torch.as_tensor(
                frame["evidence_score"].to_numpy() if "evidence_score" in frame else np.zeros(len(frame)),
                dtype=torch.float32,
                device=device,
            )
            for name, frame in bundle.edge_frames.items()
        },
        tf_mask=torch.as_tensor(
            np.isin(np.arange(bundle.num_genes), bundle.edge_indices["tg"][0]),
            dtype=torch.float32,
            device=device,
        ),
        gene_applicability=to_tensor(bundle.gene_applicability)
        if bundle.gene_applicability is not None
        else None,
        pathway_applicability=to_tensor(bundle.pathway_applicability)
        if bundle.pathway_applicability is not None
        else None,
    )


class LearnableEdgeWeights(nn.Module):
    """Projected reliabilities, initialized exactly at the Methods unit prior."""

    def __init__(self, graph: GraphSpecification, init_logit: float | None = None):
        super().__init__()
        self.weights = nn.ParameterDict()
        for name, relation in graph.relations.items():
            self.weights[name] = nn.Parameter(torch.ones(relation.num_edges, dtype=torch.float32))

    def forward(self, relation_name: str) -> torch.Tensor:
        return self.weights[relation_name].clamp(0.0, 1.0)

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {name: self(name) for name in self.weights}

    @torch.no_grad()
    def project_(self) -> None:
        for value in self.weights.values():
            value.clamp_(0.0, 1.0)

    def detached(self) -> Dict[str, torch.Tensor]:
        return {name: weight.detach().clone() for name, weight in self.as_dict().items()}

    def regularization_loss(self, q_tg: torch.Tensor | None = None) -> torch.Tensor:
        losses = []
        if "tg" in self.weights and q_tg is not None and q_tg.numel():
            # TF priors are undefined when an endpoint is unmeasured.
            observed = torch.isfinite(q_tg)
            residual = torch.where(observed, self("tg") - q_tg, 0.0)
            losses.append(residual.square().sum() / observed.sum().clamp_min(1))
        pathway_weights = [
            self(name) for name in ("gp", "pp") if name in self.weights and self.weights[name].numel()
        ]
        if pathway_weights:
            losses.append((1.0 - torch.cat(pathway_weights)).square().mean())
        if "gg" in self.weights and self.weights["gg"].numel():
            losses.append(self("gg").abs().mean())
        return torch.stack(losses).sum() if losses else next(self.parameters()).sum() * 0.0


def relation_table_to_numpy(bundle: DatasetBundle, name: str) -> np.ndarray:
    return bundle.edge_indices[name]


# ============================================================================
# Node encoding and ordered perturbation-response propagation
# ============================================================================


class FixedEdgeWeights(nn.Module):
    def __init__(self, weights: Dict[str, torch.Tensor]):
        super().__init__()
        for name, weight in weights.items():
            self.register_buffer(name, weight.detach().clone())

    def forward(self, relation_name: str) -> torch.Tensor:
        return getattr(self, relation_name)

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {name: value for name, value in self.named_buffers() if name in {"gg", "tg", "gp", "pp"}}


def _mask_features(features, applicability):
    if applicability is None:
        return features
    applicability = applicability.reshape(-1).to(device=features.device, dtype=features.dtype)
    if applicability.numel() * 5 == features.shape[1]:
        applicability = applicability.repeat_interleave(5)
    if applicability.numel() != features.shape[1]:
        raise ValueError("Type-applicability mask and node-feature width differ.")
    if features.layout == torch.strided:
        return features * applicability
    features = features.coalesce()
    return torch.sparse_coo_tensor(
        features.indices(),
        features.values() * applicability[features.indices()[1]],
        features.shape,
        device=features.device,
    ).coalesce()


def _project_features(features, layer):
    if features.layout == torch.strided:
        return layer(features)
    return torch.sparse.mm(features, layer.weight.t())


class NodeEncoder(nn.Module):
    """Type-specific encoders of [x, TF role, z, ID, vec(T)] and [ID, vec(T)].

    Splitting the first affine map is algebraically identical to concatenating
    all inputs, but avoids repeating the 12,725-column tensor for every cell.
    """

    def __init__(self, graph, config):
        super().__init__()
        self.graph = graph
        hidden, id_dim = int(config["hidden_dim"]), int(config["id_dim"])
        self.gene_id = nn.Embedding(graph.num_genes, id_dim)
        self.pathway_id = nn.Embedding(graph.num_pathways, id_dim)
        self.gene_id_projection = nn.Linear(id_dim, hidden, bias=False)
        self.pathway_id_projection = nn.Linear(id_dim, hidden, bias=False)
        self.gene_evidence_projection = nn.Linear(graph.gene_meta_dim, hidden, bias=False)
        self.pathway_evidence_projection = nn.Linear(graph.pathway_meta_dim, hidden, bias=False)
        self.gene_dynamic_projection = nn.Linear(3, hidden)
        self.pathway_bias = nn.Parameter(torch.zeros(hidden))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(float(config.get("dropout", 0.0)))
        self.gene_features = _mask_features(graph.gene_metadata, getattr(graph, "gene_applicability", None))
        self.pathway_features = _mask_features(
            graph.pathway_metadata, getattr(graph, "pathway_applicability", None)
        )
        tf_role = getattr(graph, "tf_mask", None)
        if tf_role is None:
            tf_role = torch.zeros(graph.num_genes, device=graph.gene_metadata.device)
            tf_role[graph.relations["tg"].index[0].unique()] = 1
        self.register_buffer("tf_role", tf_role.float())
        self._static_cache = None

    def train(self, mode=True):
        self._static_cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._static_cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def forward(self, x, z):
        cache_allowed = not self.training and not torch.is_grad_enabled()
        if cache_allowed and self._static_cache is not None:
            gene_static, pathway_static = self._static_cache
        else:
            gene_static = self.gene_id_projection(self.gene_id.weight) + _project_features(
                self.gene_features, self.gene_evidence_projection
            )
            pathway_static = (
                self.pathway_id_projection(self.pathway_id.weight)
                + _project_features(self.pathway_features, self.pathway_evidence_projection)
                + self.pathway_bias
            )
            if cache_allowed:
                self._static_cache = (gene_static, pathway_static)
        dynamic = torch.stack((x, self.tf_role.expand_as(x), z), dim=-1)
        gene = self.dropout(self.activation(gene_static[None] + self.gene_dynamic_projection(dynamic)))
        pathway = self.dropout(self.activation(pathway_static)).unsqueeze(0).expand(x.shape[0], -1, -1)
        return gene, pathway


class MediatedPropagation(nn.Module):
    """Mediated propagation with biological pruning, following Methods L1-L4."""

    def __init__(self, hidden_dim, tau_tg, topk_tg, tau_gp, topk_gp, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.tau_tg, self.topk_tg = tau_tg, topk_tg
        self.tau_gp, self.topk_gp = tau_gp, topk_gp
        for name in ("gg", "gp", "pp", "pg"):
            setattr(self, "mlp_" + name, build_mlp(hidden_dim, [hidden_dim], hidden_dim, dropout))
        for name in (
            "w_gg",
            "w_pp",
            "w_pg",
            "gg_query",
            "gg_key",
            "tg_query",
            "tg_key",
            "tg_value_tf",
            "tg_value_gene",
            "gp_query",
            "gp_key",
            "gp_value",
        ):
            setattr(self, name, nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.gg_bias = nn.Parameter(torch.zeros(()))
        self._layouts = {}

    def initialize_graph_scale(self, graph):
        # Scale value projections for unnormalized pathway sums in L3 and L4.
        with torch.no_grad():
            for name, relation, targets in (
                ("w_pp", "pp", graph.num_pathways),
                ("w_pg", "gp", graph.num_genes),
            ):
                mean_degree = graph.relations[relation].num_edges / max(targets, 1)
                getattr(self, name).weight.div_(max(1.0, mean_degree))

    def _mediator_attention(
        self, query, key, edges, weight, evidence, blocked, name, threshold, topk, num_targets
    ):
        logits = edge_dot(query, key, edges) / math.sqrt(self.hidden_dim)
        scores = torch.sigmoid(logits * weight + evidence)
        # Removing weights from logits would produce sigmoid(0)=0.5 and allow
        # deleted edges to be reselected. Exclude them before top-k instead.
        if blocked is not None:
            scores = scores.masked_fill(blocked.bool(), float("-inf"))
        key_layout = (name, edges.data_ptr(), edges.device)
        if key_layout not in self._layouts:
            self._layouts[key_layout] = incoming_edge_layout(edges[1], num_targets)
        return biological_pruning(scores, edges[1], num_targets, threshold, topk, self._layouts[key_layout])

    def gene_propagation(self, graph, edge_weights, gene_states, evidence):
        """L1. Exchange perturbation-conditioned messages between genes."""
        query = self.gg_query(gene_states)
        key = self.gg_key(gene_states)
        value = self.w_gg(gene_states)
        bias = self.gg_bias.sigmoid() * edge_weights("gg") * (1.0 + evidence.get("gg", 0.0))

        # Group prior edges by receiver block. Each query still sees every gene.
        block = 64
        edges = graph.relations["gg"].index
        layout = ("gg", edges.data_ptr(), edges.device)
        if layout not in self._layouts:
            source, target = edges
            group = target // block
            order = group.argsort()
            sizes = group.bincount(minlength=math.ceil(graph.num_genes / block)).tolist()
            positions = (target[order] % block) * graph.num_genes + source[order]
            self._layouts[layout] = order, sizes, positions.split(sizes)
        order, sizes, positions = self._layouts[layout]

        def attend(q, k, v, indices, weights):
            prior = q.new_zeros(q.size(1) * k.size(1))
            prior.index_add_(0, indices, weights.to(q.dtype))
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.hidden_dim)
            return (scores + prior.view(q.size(1), -1)).softmax(dim=-1) @ v

        outputs = []
        for q, indices, weights in zip(query.split(block, dim=1), positions, bias[order].split(sizes)):
            if torch.is_grad_enabled():
                out = checkpoint(attend, q, key, value, indices, weights, use_reentrant=False)
            else:
                out = attend(q, key, value, indices, weights)
            outputs.append(out)
        return self.mlp_gg(gene_states) + torch.cat(outputs, dim=1)

    def tf_regulation(self, graph, edge_weights, h1, evidence, blocked):
        """L2. Select incoming TF regulators for each target gene."""
        tg = graph.relations["tg"].index
        tg_selected = self._mediator_attention(
            self.tg_query(h1),
            self.tg_key(h1),
            tg,
            edge_weights("tg"),
            evidence.get("tg", 0.0),
            blocked.get("tg"),
            "tg",
            self.tau_tg,
            self.topk_tg,
            graph.num_genes,
        )
        h2 = self.tg_value_gene(h1) + sparse_aggregate(self.tg_value_tf(h1), tg, tg_selected, graph.num_genes)
        return h2, tg_selected

    def pathway_aggregation(self, graph, edge_weights, h2, pathway_states, evidence, blocked):
        """L3. Select member genes and propagate through the pathway hierarchy."""
        gp = graph.relations["gp"].index
        pp = graph.relations["pp"].index
        gp_selected = self._mediator_attention(
            self.gp_query(pathway_states),
            self.gp_key(h2),
            gp,
            edge_weights("gp"),
            evidence.get("gp", 0.0),
            blocked.get("gp"),
            "gp",
            self.tau_gp,
            self.topk_gp,
            graph.num_pathways,
        )
        bar_h3 = self.mlp_gp(pathway_states) + sparse_aggregate(
            self.gp_value(h2), gp, gp_selected, graph.num_pathways
        )
        h3 = self.mlp_pp(bar_h3) + sparse_aggregate(
            self.w_pp(bar_h3), pp, edge_weights("pp"), graph.num_pathways
        )
        return h3, gp_selected

    def gene_response(self, graph, edge_weights, h2, h3, blocked):
        """L4. Return refined pathway states to member genes before decoding."""
        gp = graph.relations["gp"].index
        pg_weight = edge_weights("gp")
        if "gp" in blocked:
            pg_weight = pg_weight.unsqueeze(0) * (~blocked["gp"].bool()).to(pg_weight.dtype)
        return self.mlp_pg(h2) + sparse_aggregate(self.w_pg(h3), gp.flip(0), pg_weight, graph.num_genes)

    def forward(
        self,
        graph,
        edge_weights,
        gene_states,
        pathway_states,
        blocked_mediator_masks: Optional[Dict[str, torch.Tensor]] = None,
        return_subgraph=False,
    ):
        blocked = blocked_mediator_masks or {}
        evidence = getattr(graph, "edge_evidence", None) or {}
        h1 = self.gene_propagation(graph, edge_weights, gene_states, evidence)
        h2, tg_selected = self.tf_regulation(graph, edge_weights, h1, evidence, blocked)
        h3, gp_selected = self.pathway_aggregation(graph, edge_weights, h2, pathway_states, evidence, blocked)
        final_gene = self.gene_response(graph, edge_weights, h2, h3, blocked)
        result = {"gene_states": final_gene, "pathway_states": h3}
        if return_subgraph:
            result.update(tg_selected=tg_selected, gp_selected=gp_selected, h1=h1, h2=h2)
        return result


class EvidenceGuidedGraphTransformer(nn.Module):
    """Predict perturbation responses with the Evidence-guided Graph Transformer."""

    model_name = "Evidence-guided Graph Transformer"

    def __init__(self, graph: GraphSpecification, config, edge_weights):
        super().__init__()
        self.graph = graph
        self.hidden_dim = int(config["hidden_dim"])
        self.edge_weights = FixedEdgeWeights(edge_weights)
        self.encoder = NodeEncoder(graph, config)
        self.backbone = MediatedPropagation(
            self.hidden_dim,
            float(config["tau_tg"]),
            int(config["topk_tg"]),
            float(config["tau_gp"]),
            int(config["topk_gp"]),
            float(config.get("dropout", 0.0)),
        )
        self.backbone.initialize_graph_scale(graph)
        self.decoder = build_mlp(self.hidden_dim, [self.hidden_dim], 1, float(config.get("dropout", 0.0)))
        nn.init.normal_(self.decoder[-1].weight, std=0.001)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x, z, blocked_mediator_masks=None, return_subgraph=False):
        gene, pathway = self.encoder(x, z)
        result = self.backbone(
            self.graph, self.edge_weights, gene, pathway, blocked_mediator_masks, return_subgraph
        )
        result["delta_hat"] = self.decoder(result["gene_states"]).squeeze(-1)
        return result


# ============================================================================
# Control-based TF relevance and graph calibration
# ============================================================================


def compute_tf_relevance_prior(
    control_x: np.ndarray,
    tg_edge_index: np.ndarray,
    num_genes: int,
    alpha: float = 1.0,
    show_progress: bool = False,
    n_estimators: int = 10,
    seed: int = 7,
    max_samples: float = 0.8,
    max_features: float = 0.8,
    return_details: bool = False,
    device: str = "auto",
):
    """Prior-constrained bagging ridge from training controls only.

    Each estimator bootstraps control rows and samples candidate TF features
    without replacement. The bootstrap rows are shared across target fits in an
    estimator, permitting one sufficient-statistics computation. Coefficients
    are averaged only across estimators that included the corresponding TF.
    Expression is not standardized; alpha is the ridge squared-L2 penalty.
    """
    controls = np.asarray(control_x, dtype=np.float32)
    if controls.ndim != 2 or controls.shape[1] != num_genes or len(controls) < 2:
        raise ValueError("Ridge calibration needs at least two training controls and the aligned gene panel.")
    if not np.isfinite(controls).all() or alpha <= 0 or n_estimators < 1:
        raise ValueError("Controls must be finite; ridge alpha and n_estimators must be positive.")
    if not 0 < max_samples <= 1 or not 0 < max_features <= 1:
        raise ValueError("Bagging sample and feature fractions must lie in (0, 1].")
    src, dst = np.asarray(tg_edge_index, dtype=np.int64)
    sums = np.zeros(len(src), dtype=np.float64)
    counts = np.zeros(len(src), dtype=np.int64)
    intercept = np.zeros(num_genes, dtype=np.float64)
    tf_union = np.unique(src)
    tf_lookup = np.full(num_genes, -1, dtype=np.int64)
    tf_lookup[tf_union] = np.arange(len(tf_union))
    order = np.argsort(dst, kind="stable")
    starts = np.searchsorted(dst[order], np.arange(num_genes + 1))
    targets = np.flatnonzero(np.diff(starts))
    rng = np.random.default_rng(seed)
    n_rows = max(2, int(round(len(controls) * max_samples)))
    use_cuda = torch.cuda.is_available() if device == "auto" else device.startswith("cuda")
    stats_device = torch.device(("cuda" if use_cuda else "cpu") if device == "auto" else device)
    progress = tqdm(
        total=n_estimators * len(targets),
        desc="Bagging ridge TF prior",
        unit="fit",
        disable=not show_progress,
    )
    with threadpool_limits(limits=1):
        for estimator in range(n_estimators):
            if len(targets) == 0:
                break
            progress.set_description(f"TF ridge bag {estimator + 1}/{n_estimators}")
            sampled = controls[rng.integers(0, len(controls), size=n_rows)]
            # Mean-centered normal equations exactly represent Ridge with an
            # unpenalized intercept. Use double precision for reproducibility.
            means = sampled.mean(axis=0, dtype=np.float64)
            centered = torch.as_tensor(sampled, dtype=torch.float64, device=stats_device)
            centered = centered - torch.as_tensor(means, device=stats_device)
            covariance = (centered[:, tf_union].T @ centered).cpu().numpy()
            del centered
            for target in targets:
                ids = order[starts[target] : starts[target + 1]]
                size = max(1, int(round(len(ids) * max_features)))
                chosen = np.sort(rng.choice(ids, size=size, replace=False))
                features = src[chosen]
                rows = tf_lookup[features]
                gram = covariance[np.ix_(rows, features)].copy()
                gram.flat[:: size + 1] += alpha
                rhs = covariance[rows, target]
                beta = solve(gram, rhs, assume_a="pos", check_finite=False)
                sums[chosen] += beta
                counts[chosen] += 1
                intercept[target] += means[target] - means[features] @ beta
                progress.update(1)
    progress.close()
    beta = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    fitted = counts > 0
    c_beta = float(np.median(np.abs(beta[fitted]))) if fitted.any() else 0.0
    relevance = (np.abs(beta) / (np.abs(beta) + c_beta + 1e-8)).astype(np.float32)
    details = {
        "beta": beta.astype(np.float32),
        "intercept": (intercept / n_estimators).astype(np.float32),
        "coefficient_estimator_counts": counts,
        "c_beta": c_beta,
        "settings": {
            "alpha": alpha,
            "n_estimators": n_estimators,
            "seed": seed,
            "max_samples": max_samples,
            "max_features": max_features,
            "num_training_controls": len(controls),
            "bootstrap_rows": n_rows,
            "standardized": False,
            "sufficient_statistics_device": str(stats_device),
        },
    }
    return (relevance, details) if return_details else relevance


class GraphCalibrationModel(nn.Module):
    def __init__(
        self, graph: GraphSpecification, edge_weights: LearnableEdgeWeights, q_tg_prior: torch.Tensor, config
    ):
        super().__init__()
        self.graph = graph
        self.edge_weights = edge_weights
        self.register_buffer("q_tg_prior", q_tg_prior)
        self.encoder = NodeEncoder(graph, config)
        hidden = int(config["hidden_dim"])
        dropout = float(config.get("dropout", 0.0))
        self.backbone = MediatedPropagation(
            hidden,
            float(config["tau_tg"]),
            int(config["topk_tg"]),
            float(config["tau_gp"]),
            int(config["topk_gp"]),
            dropout,
        )
        self.backbone.initialize_graph_scale(graph)
        self.decoder = build_mlp(hidden, [hidden], 1, dropout)
        nn.init.normal_(self.decoder[-1].weight, std=0.001)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)
        gene, pathway = self.encoder(x.masked_fill(mask, 0.0), torch.zeros_like(x))
        result = self.backbone(self.graph, self.edge_weights, gene, pathway)
        return {"x_hat": self.decoder(result["gene_states"]).squeeze(-1)}

    def graph_regularization(self):
        return self.edge_weights.regularization_loss(q_tg=self.q_tg_prior)


# Compatibility for imports from the earlier compact release.
PerturbationResponseModel = EvidenceGuidedGraphTransformer
MechanisticBackbone = MediatedPropagation
prune_attention_per_target = biological_pruning
