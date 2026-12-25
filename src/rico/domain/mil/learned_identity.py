"""G's FIT-only annotation identity, fixed teacher and learned student geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast, override

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from rico.files import FileSource, open_binary
from rico.hashing import ordered_strings_sha256

from .fit_folds import validate_fold
from .serialization import file_sha256, tensor_sha256
from .tensors import DependencyState, GraphDescriptor, GraphPack

if TYPE_CHECKING:
    from .graph_neighborhoods import RegulatoryNeighborhoods
    from .inputs import PreparedResponseData, ResponseEnvironment

ANNOTATION_SHA = "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94"
AVAILABILITY_SHA = "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9"
STRING_SHA = "41d34620f5e67618fa0011b35d847fb589318f9d54fcedd33b1a86dc461e5421"
G_MSE_SCALE = 12.667215347290039
G_WIDTH = 256
G_SPLITS = ("fit", "tune", "hold")
PUBLISHED_FIT_SHA = "bf77a8401703b4ce7cf1fc0109f913b570e9c76d44139f0d7e9853c73666b52f"
PUBLISHED_TUNE_SHA = "7ea7663ce608316434578ae4d3a53959e8518abd831f2f64156c3c6e339e189b"
PUBLISHED_HOLD_SHA = "b61923b099336dfd1cb161259a6cfa972565b50f70c27b66fa8f0e91114a3eb8"


def published_fit(data: PreparedResponseData) -> bool:
    """Recognize only the exact published 733/82/272 ordered membership."""
    if len(data.perturbations["fit"]) == 1703:
        return False
    if (
        len(data.perturbations["fit"]) != 733
        or len(data.perturbations["tune"]) != 82
        or len(data.perturbations["hold"]) != 1242
        or ordered_strings_sha256(data.perturbations["fit"]) != PUBLISHED_FIT_SHA
        or ordered_strings_sha256(data.perturbations["tune"]) != PUBLISHED_TUNE_SHA
        or ordered_strings_sha256(data.perturbations["hold"][:272])
        != PUBLISHED_HOLD_SHA
    ):
        raise ValueError("Published membership differs")
    return True


def subset_fit(data: PreparedResponseData) -> bool:
    if data.fit_fold is not None:
        validate_fold(data.perturbations, data.fit_fold, data.original_fold_fit)
        return True
    return published_fit(data)


class GFeatures(TypedDict):
    annotations: Tensor
    teacher: Tensor
    interaction: Tensor
    annotation_sha256: str
    availability_sha256: str
    interaction_sha256: str


def normalize_fit(values: Tensor, fit: Tensor) -> Tensor:
    """Center and standardize every row from the FIT population only."""
    support = values[fit]
    return (values - support.mean(0)) / support.std(0, unbiased=False).clamp_min(1e-6)


@torch.no_grad()
def annotation_pca(
    annotations: Tensor, fit: Tensor, width: int
) -> tuple[Tensor, Tensor]:
    """Archived raw_fit initialization: FIT-standardized PCA, then fixed teacher."""
    x = annotations.double()
    sd = x[fit].std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    x = (x - x[fit].mean(0)) / sd.clamp_min(floor)
    x -= x[fit].mean(0)
    inactive = x[fit].abs().amax(0) == 0
    x[:, inactive] = 0
    a = x[fit]
    vals, u = torch.linalg.eigh(a @ a.T)
    if not bool((vals[-width] > 0) & (vals[-width - 1] < vals[-width])):
        raise ValueError("No unique FIT annotation PCA boundary")
    v = (a.T @ u[:, -width:].flip(1)) / vals[-width:].flip(0).sqrt()
    v *= v.gather(0, v.abs().argmax(0, keepdim=True)).sign()
    v[inactive] = 0
    scale = (a @ v).std(0, unbiased=False)
    if not bool((scale > 0).all()):
        raise ValueError("Degenerate FIT annotation projection")
    x = (x / math.sqrt(x.shape[1])).float()
    weight = (v * math.sqrt(x.shape[1]) / scale).float()
    return x, weight


@torch.no_grad()
def response_projection(x: Tensor, y: Tensor, width: int) -> Tensor:
    """G response_init: two gradient steps toward sign-fixed FIT response PCs."""
    a = x.detach().cpu().double()
    b = y.detach().cpu().double()
    b = b - b.mean(0)
    values, vectors = torch.linalg.eigh(b @ b.T)
    if not bool((values[-width] > 0) & (values[-width] > values[-width - 1])):
        raise ValueError("No unique FIT response PCA boundary")
    scores = vectors[:, -width:].flip(1) * values[-width:].flip(0).sqrt()
    scores *= scores.gather(0, scores.abs().argmax(0, keepdim=True)).sign()
    rate = torch.linalg.eigvalsh(a @ a.T)[-1].reciprocal()
    w = rate * (a.T @ scores)
    w += rate * (a.T @ (scores - a @ w))
    scale = (a @ w).std(0, unbiased=False)
    if not bool(torch.isfinite(scale).all() & (scale > 0).all()):
        raise ValueError("Degenerate FIT response initialization")
    return (w / scale).to(x)


def corrected_string(value: Tensor, missing: Tensor) -> Tensor:
    """Zero the verified unsupported rows after historical STRING scaling."""
    if value.ndim != 2 or value.shape[1] != 112 or missing.shape != (len(value),):
        raise ValueError("G requires aligned STRING112 and availability")
    if not bool(missing.any()) or not torch.equal(
        (value == value[missing][0]).all(1), missing
    ):
        raise ValueError("STRING unsupported-row signature differs")
    result = value.clone()
    result[missing] = 0
    return result


def prepare_features(
    data: PreparedResponseData, annotations: FileSource, availability: FileSource
) -> GFeatures:
    """Authenticate exact historical source records before creating learned-G inputs."""
    if (
        file_sha256(annotations) != ANNOTATION_SHA
        or file_sha256(availability) != AVAILABILITY_SHA
    ):
        raise ValueError("G annotation or STRING availability source differs")
    restricted = subset_fit(data)
    device = data.identity.device
    fit = data.split_rows["fit"]
    if data.identity.shape != (2057, 176) or not torch.equal(
        torch.cat([data.split_rows[k] for k in G_SPLITS]),
        torch.arange(2057, device=device),
    ):
        raise ValueError("G requires the original ordered prepared response bank")
    with open_binary(annotations) as f, np.load(f, allow_pickle=False) as a:
        raw = torch.as_tensor(
            a["modern_annotations"], device=device, dtype=torch.float64
        )
    with open_binary(availability) as f, np.load(f, allow_pickle=False) as a:
        original_ids = a["ids"].astype(str)
        query_ids = data.mechanism_graph["hgnc_ids"].astype(str)
        if restricted:
            lookup = {name: i for i, name in enumerate(original_ids)}
            if len(lookup) != 2057 or set(query_ids) != set(lookup):
                raise ValueError("Published query identity differs")
            order = np.asarray([lookup[name] for name in query_ids])
        else:
            np.testing.assert_array_equal(original_ids, query_ids)
            order = np.arange(2057)
        raw = raw[torch.as_tensor(order, device=device)]
        missing = torch.as_tensor(~a["string"][order], device=device)
    if raw.shape != (2057, 6766) or (
        not restricted
        and [int(missing[data.split_rows[k]].sum()) for k in G_SPLITS] != [168, 2, 5]
    ):
        raise ValueError("G source axes or support inventory differ")
    interaction = corrected_string(data.identity[:, 64:], missing)
    if (
        tensor_sha256(interaction[torch.as_tensor(np.argsort(order), device=device)])
        != STRING_SHA
    ):
        raise ValueError("Corrected STRING does not match exact historical tensor")
    x, w = annotation_pca(raw, fit, G_WIDTH)
    if not restricted and int((x[fit].abs().amax(0) == 0).sum()) != 403:
        raise ValueError("G FIT annotation support differs")
    return GFeatures(
        annotations=x,
        teacher=normalize_fit(x @ w, fit),
        interaction=interaction,
        annotation_sha256=ANNOTATION_SHA,
        availability_sha256=AVAILABILITY_SHA,
        interaction_sha256=tensor_sha256(interaction),
    )


def install_features(
    data: PreparedResponseData, state: DependencyState, features: GFeatures
) -> DependencyState:
    """Use fixed annotation-PCA teacher features, with no legacy Family/control input."""
    restricted = subset_fit(data)
    if (
        features["annotation_sha256"] != ANNOTATION_SHA
        or features["availability_sha256"] != AVAILABILITY_SHA
        or (not restricted and features["interaction_sha256"] != STRING_SHA)
        or tensor_sha256(features["interaction"]) != features["interaction_sha256"]
    ):
        raise ValueError("G feature artifact differs")
    teacher = features["teacher"]
    if (
        teacher.shape != (2057, G_WIDTH)
        or features["annotations"].shape != (2057, 6766)
        or any(bool(v.count_nonzero()) for v in state["shift"].values())
    ):
        raise ValueError("G requires the fixed teacher and zero shifts")
    # The authenticated original bank remains unchanged. Remove its legacy
    # identity/control parameters from the model's working dependency mapping.
    blocked = {
        "family",
        "family_frame",
        "family_target",
        "control_model",
        "control_family",
        "control",
        "student_family",
        "proxy_family",
    }
    state = cast(DependencyState, {k: v for k, v in state.items() if k not in blocked})
    state["identity_encoder"] = "learned_g"
    state["family"] = teacher
    state["student_family"] = teacher
    state["proxy_family"] = teacher
    state["control"] = {"fit": teacher[data.split_rows["fit"], :0]}
    residual = state.get("off_basis")
    if (
        residual is None
        or residual["reliability"].shape != (len(data.split_rows["fit"]),)
        or not bool(
            ((residual["reliability"] >= 0.05) & (residual["reliability"] <= 1)).all()
        )
    ):
        raise ValueError("G requires the original FIT residual reliability")
    # Historical G computes the QR residual against the frozen response basis.
    q, r = torch.linalg.qr(state["basis"].double(), mode="reduced")
    if torch.linalg.matrix_rank(r) != state["basis"].shape[1]:
        raise ValueError("G decoder basis is rank deficient")
    y = data.fit_truth.double()
    bank = (y - (y @ q) @ q.T).to(state["basis"].dtype)
    torch.testing.assert_close(bank, residual["bank"], rtol=1e-5, atol=1e-7)
    state["off_basis"] = {"bank": bank, "reliability": residual["reliability"]}
    data.identity = torch.cat((teacher, features["interaction"]), 1)
    if data.fit_fold is None:
        data.gene_mse_scale = data.gene_mse_scale.new_tensor(G_MSE_SCALE)
    data.prepared_proxy_geometry = None
    return state


class LearnedIdentity(nn.Module):
    """Train full supported annotation loadings and a direct FIT reconstruction head."""

    x: Tensor
    fit: Tensor
    inactive: Tensor

    def __init__(
        self, x: Tensor, fit: Tensor, weight: Tensor, query_width: int, genes: int
    ) -> None:
        super().__init__()
        self.register_buffer("x", x, persistent=False)
        self.register_buffer("fit", fit, persistent=False)
        inactive = x[fit].abs().amax(0) == 0
        self.register_buffer("inactive", inactive, persistent=False)
        if weight.shape[0] != x.shape[1] or bool(weight[inactive].count_nonzero()):
            raise ValueError("G loading support differs")
        self.projection = nn.Parameter(weight.clone())

        def supported(g: Tensor) -> Tensor:
            return g.masked_fill(inactive[:, None], 0)

        self.projection.register_hook(supported)
        self.reconstruction = nn.Parameter(weight.new_zeros(query_width, genes))

    @override
    def forward(self) -> Tensor:
        return normalize_fit(self.x @ self.projection, self.fit)


def proxy_similarity(
    identity: Tensor, ep: RegulatoryNeighborhoods, split_rows: dict[str, Tensor]
) -> Tensor:
    """Differentiable cosine geometry shared by all query and donor features."""
    roots = torch.cat([ep.roots[k] for k in G_SPLITS])
    rows = torch.cat([split_rows[k] for k in G_SPLITS])
    raw = identity.new_zeros((ep.gene_count, identity.shape[1])).index_copy(
        0, roots, identity[rows]
    )
    unit = F.normalize(normalize_fit(raw, ep.roots["fit"]), dim=1)
    return unit @ unit[ep.roots["fit"]].T


@dataclass(frozen=True)
class IdentityView:
    features: dict[str, Tensor]
    similarity: Tensor | None = None

    def graph(self, descriptor: GraphDescriptor) -> GraphDescriptor:
        if self.similarity is None:
            return descriptor
        return {**descriptor, "similarity": self.similarity}


def identity_view(
    learned: LearnedIdentity | None, env: ResponseEnvironment
) -> IdentityView:
    if learned is None:
        return IdentityView(env.context["student_features"])
    z = learned()
    rows = {
        k: torch.arange(
            env.offsets[k],
            env.offsets[k] + len(env.context["student_features"][k]),
            device=z.device,
        )
        for k in G_SPLITS
    }
    features = {
        k: torch.cat(
            (z[rows[k]], env.context["student_features"][k][:, z.shape[1] :]), 1
        )
        for k in G_SPLITS
    }
    return IdentityView(features, proxy_similarity(z, env.episodes, rows))


def dynamic_seeds(
    ep: RegulatoryNeighborhoods,
    pack: GraphPack,
    roots: Tensor,
    hidden: Tensor | None,
    ranking: torch.return_types.topk,
) -> GraphPack:
    """Reweight missing graph seeds with live eligible top-16 scores (gradient retained)."""
    gp = torch.nonzero(pack["nodes"] < ep.gene_count).flatten()
    genes = pack["nodes"][gp]
    query = ep.row[roots][pack["owner"][gp]]
    row = ep.row[genes]
    missing = (row < 0) | (row == query)
    if hidden is not None:
        missing |= hidden[row.clamp_min(0)]
    gp, genes, query = gp[missing], genes[missing], query[missing]
    candidates = ranking.indices[genes]
    order = torch.arange(ep.proxy.candidates, device=roots.device).expand_as(candidates)
    selected = (
        order.masked_fill(candidates == query[:, None], ep.proxy.candidates + 1)
        .topk(ep.proxy.neighbors, largest=False)
        .indices
    )
    donors = candidates.gather(1, selected)
    logits = ranking.values[genes].gather(1, selected)
    safe = torch.isfinite(logits).all() & (donors != query[:, None]).all()
    if hidden is not None:
        safe &= ~hidden[donors].any()
    torch.ops.aten._assert_async.msg(safe, "Ineligible graph donor")
    proxy = (
        (logits / ep.proxy.temperature).softmax(-1)[..., None] * ep.values[donors]
    ).sum(1)
    return {**pack, "seed": pack["seed"].index_copy(0, gp, proxy)}


def masked_proxy_squared_error(
    similarity: Tensor, roots: Tensor, values: Tensor, rows: Tensor, hidden: Tensor
) -> tuple[Tensor, Tensor]:
    """Return each query-coordinate error and the fixed FIT target power."""
    logits, ids = (
        similarity[roots[rows]].masked_fill(hidden[None], -torch.inf).topk(16, dim=1)
    )
    torch.ops.aten._assert_async.msg(
        hidden[rows].all() & torch.isfinite(logits).all() & ~hidden[ids].any(),
        "Bad FIT donor mask",
    )
    target = values.detach().float()
    estimate = ((logits / 0.18).softmax(-1)[..., None] * target[ids]).sum(1)
    return (estimate - target[rows]).square(), target.square().mean().clamp_min(1e-12)


def masked_proxy_loss(
    similarity: Tensor,
    roots: Tensor,
    values: Tensor,
    rows: Tensor,
    hidden: Tensor,
    *,
    reliability: Tensor | None = None,
) -> Tensor:
    """Preserve the historical mean; optionally weight only query-level MSE."""
    squared, power = masked_proxy_squared_error(similarity, roots, values, rows, hidden)
    if reliability is None:
        return squared.mean() / power
    if reliability.shape != rows.shape or reliability.requires_grad:
        raise ValueError("Expected one fixed FIT reliability weight per masked query")
    return (squared.mean(1) * reliability).mean() / power
