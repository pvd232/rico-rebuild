"""Validated tensor-only boundary for prepared response/program inputs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal, cast, overload

import numpy as np
import torch
from torch.nn import functional as F

from rico.domain.mil.config import ResponseProxy
from rico.domain.mil.graph_neighborhoods import RegulatoryNeighborhoods
from rico.domain.regulatory_response_graph import proxy_responses
from rico.files import FileSource, open_binary

from .serialization import load_tensor_file, tensor_sha256
from .tensors import (
    CellPoolPayload,
    DependencyState,
    EpisodesPayload,
    GraphDescriptor,
    GraphPack,
    InputManifest,
    PreparedResponsePayload,
    ProxyGeometry,
    ResponseContext,
)

EPISODE_FIELDS = (
    "n",
    "row",
    "values",
    "similarity",
    "roots",
    "text",
    "regulatory",
    "gene_count",
    "region_count",
    "node_table",
    "first_table",
    "root_table",
    "edge_tables",
    "active_relations",
)


@torch.no_grad()
def proxy_geometry(
    ep: RegulatoryNeighborhoods,
    split_rows: dict[str, torch.Tensor],
    state: DependencyState,
) -> ProxyGeometry:
    """Fit proxy normalization on FIT genes and retain its input identity."""
    proxy_family = state.get("proxy_family", state["family"])
    if (
        proxy_family.shape != state["family"].shape
        or not torch.isfinite(proxy_family).all()
    ):
        raise ValueError("Invalid proxy descriptor axis or values")
    family = proxy_family.new_zeros(ep.gene_count, proxy_family.shape[1])
    for split in split_rows:
        family[ep.roots[split]] = proxy_family[split_rows[split]]
    support = family[ep.roots["fit"]]
    normalized = F.normalize(
        (family - support.mean(0)) / support.std(0, unbiased=False).clamp_min(1e-6),
        dim=1,
    )
    similarity = normalized @ normalized[ep.roots["fit"]].T
    return ProxyGeometry(
        similarity=similarity,
        family_sha256=tensor_sha256(proxy_family),
        graph_values_sha256=tensor_sha256(state["graph_values"]),
    )


class PreparedRegulatoryEpisodes(RegulatoryNeighborhoods):
    """Resident execution from a declared tensor schema, without historical objects."""

    def __init__(self, tensors: EpisodesPayload) -> None:
        if set(tensors) != set(EPISODE_FIELDS):
            raise ValueError("Prepared episode schema differs")
        for name in EPISODE_FIELDS:
            setattr(self, name, tensors[name])
        if self.row.ndim != 1 or self.gene_count != len(self.row):
            raise ValueError("Invalid prepared gene axis")
        if self.n != len(self.roots["fit"]) or self.values.shape != (self.n, 64):
            raise ValueError("Invalid FIT response observations")
        self.ordinary_top = self.similarity.topk(self.proxy.candidates, dim=-1)
        self.cache = {}
        self.fixed_descriptors = {}

    def hide(self, idx: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        hidden = torch.zeros(self.n, dtype=torch.bool, device=idx.device)
        hidden[idx] = True
        count = max(len(idx), math.ceil(self.proxy.hidden_fraction * self.n))
        pool = torch.where(~hidden)[0]
        order = torch.randperm(len(pool), generator=generator, device=idx.device)
        hidden[pool[order[: count - len(idx)]]] = True
        return hidden


@dataclass(frozen=True)
class FeatureLayout:
    """Each perturbation has Family coordinates followed by STRING interaction features."""

    family: int
    interaction: int

    def __post_init__(self) -> None:
        if self.family <= 0 or self.interaction <= 0:
            raise ValueError(
                "Family and STRING features must each have at least one column"
            )

    @property
    def identity(self) -> int:
        return self.family + self.interaction


@dataclass
class ResponseEnvironment:
    layout: FeatureLayout
    context: ResponseContext
    fit: dict[str, torch.Tensor]
    episodes: PreparedRegulatoryEpisodes
    keys: torch.Tensor
    shifts: dict[str, torch.Tensor]
    targets: dict[str, torch.Tensor]
    offsets: dict[str, int]
    mechanism_graph: dict[str, np.ndarray]


@dataclass
class PreparedResponseData:
    response_deltas: torch.Tensor
    fit_truth: torch.Tensor
    fit_loss_targets: torch.Tensor
    identity: torch.Tensor
    split_rows: dict[str, torch.Tensor]
    perturbations: dict[str, list[str]]
    gene_ids: list[str]
    episodes: PreparedRegulatoryEpisodes
    templates: dict[str, GraphDescriptor]
    mechanism_graph: dict[str, np.ndarray]
    normalized_responses: torch.Tensor
    gene_mse_scale: torch.Tensor
    interaction_scalar: float
    offsets: dict[str, int]
    tune_truth: torch.Tensor | None = None
    prepared_proxy_geometry: ProxyGeometry | None = None
    fit_fold: int | None = None
    original_fold_fit: tuple[str, ...] | None = None

    @classmethod
    def from_payload(cls, payload: PreparedResponsePayload) -> PreparedResponseData:
        if payload.get("schema_version") != 2:
            raise ValueError("Expected tensor-only prepared input schema 2")
        fields = payload["data"]
        data = cls(
            response_deltas=fields["response_deltas"],
            fit_truth=fields["fit_truth"],
            fit_loss_targets=fields["fit_loss_targets"],
            identity=fields["identity"],
            split_rows=fields["split_rows"],
            perturbations=fields["perturbations"],
            gene_ids=fields["gene_ids"],
            templates=fields["templates"],
            normalized_responses=fields["normalized_responses"],
            gene_mse_scale=fields["gene_mse_scale"],
            interaction_scalar=fields["interaction_scalar"],
            offsets=fields["offsets"],
            episodes=PreparedRegulatoryEpisodes(fields["episodes"]),
            mechanism_graph={
                k: v.cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                for k, v in fields["mechanism_graph"].items()
            },
        )
        if (
            data.response_deltas.shape != data.fit_truth.shape
            or data.fit_loss_targets.shape != data.fit_truth.shape
        ):
            raise ValueError("FIT response and truth axes differ")
        if data.response_deltas.shape[1] != len(data.gene_ids):
            raise ValueError("Output gene axis differs")
        return data

    def feature_layout(self, state: DependencyState) -> FeatureLayout:
        """Locate the STRING block before substituting any student-only features."""
        family = state["family"]
        if (
            family.ndim != 2
            or self.identity.ndim != 2
            or len(family) != len(self.identity)
        ):
            raise ValueError(
                "Family and identity matrices must share a perturbation axis"
            )
        layout = FeatureLayout(
            family.shape[1], self.identity.shape[1] - family.shape[1]
        )
        if not torch.equal(self.identity[:, : layout.family], family):
            raise ValueError("Identity must begin with the aligned Family coordinates")
        return layout

    def fit_view(self, state: DependencyState) -> dict[str, torch.Tensor]:
        device = self.response_deltas.device
        rows = self.split_rows["fit"].to(device)
        family = state["family"][rows]
        identity = torch.cat(
            (
                family,
                self.identity[rows, self.feature_layout(state).family :],
                state["control"]["fit"],
            ),
            1,
        )
        return dict(
            memory=state["memory"],
            decoder=state["basis"],
            matched=self.response_deltas,
            mean=state["memory_mean"],
            std=state["memory_std"],
            shift=state["shift"]["fit"],
            reliability=state["reliability"],
            reliability_raw=state["reliability_raw"],
            global_truth=self.fit_loss_targets,
            identity=identity,
        )

    @torch.no_grad()
    def install_graph(self, state: DependencyState) -> dict[str, GraphDescriptor]:
        ep = self.episodes
        geometry = self.prepared_proxy_geometry
        if geometry is None:
            geometry = proxy_geometry(ep, self.split_rows, state)
        if geometry["family_sha256"] != tensor_sha256(
            state.get("proxy_family", state["family"])
        ):
            raise ValueError("Compiled graph proxy identity differs")
        if geometry["graph_values_sha256"] != tensor_sha256(state["graph_values"]):
            raise ValueError("Compiled graph response observations differ")
        ep.similarity = geometry["similarity"]
        ep.proxy = (
            ResponseProxy(
                neighbors=state["proxy_settings"]["neighbors"],
                temperature=state["proxy_settings"]["temperature"],
                hidden_fraction=state["proxy_settings"]["hidden_fraction"],
            )
            if "proxy_settings" in state
            else ResponseProxy()
        )
        ep.ordinary_top = ep.similarity.topk(ep.proxy.candidates, dim=-1)
        ep.values = state["graph_values"]
        ep.cache.clear()
        descriptors: dict[str, GraphDescriptor] = {}
        for split, template in self.templates.items():
            if "packs" not in template or "pack_chunk" not in template:
                raise ValueError(
                    "Prepared templates require packs and their chunk size"
                )
            packs: list[GraphPack] = []
            for block, old in enumerate(template["packs"]):
                roots = template["roots"][
                    block * template["pack_chunk"] : (block + 1)
                    * template["pack_chunk"]
                ]
                pack = old.copy()
                nodes = pack["nodes"]
                gp = torch.nonzero(nodes < ep.gene_count).flatten()
                gn = nodes[gp]
                qr = ep.row[roots][pack["owner"][gp]]
                proxy = proxy_responses(ep.ordinary_top, gn, qr, ep.values, ep.proxy)
                row = ep.row[gn]
                observed = (row >= 0) & (row != qr)
                seed = ep.values.new_zeros(len(nodes), ep.values.shape[1])
                seed[gp] = torch.where(
                    observed[:, None], ep.values[row.clamp_min(0)], proxy
                )
                pack["seed"] = seed
                pack["text"] = torch.zeros_like(seed)
                pack["text"][gp] = ep.text[gn] * (~observed)[:, None]
                packs.append(pack)
            descriptor = template.copy()
            descriptor["packs"] = packs
            descriptors[split] = descriptor
        ep.fixed_descriptors = descriptors
        return descriptors

    def environment(self, state: DependencyState) -> ResponseEnvironment:
        layout = self.feature_layout(state)
        family = state.get("student_family", state["family"])
        features = {
            s: torch.cat(
                (
                    family[self.split_rows[s]],
                    self.identity[self.split_rows[s], layout.family :],
                ),
                1,
            )
            for s in self.perturbations
        }
        graph = self.install_graph(state)
        context: ResponseContext = ResponseContext(
            memory=state["memory"],
            decoder=state["basis"],
            student_features=features,
            off_basis=state.get("off_basis"),
            graph=graph,
            perts=self.perturbations,
        )
        if "student_family" in state:
            if (
                family.shape != state["family"].shape
                or not torch.isfinite(family).all()
            ):
                raise ValueError("Invalid isolated student Family intervention")
            # Preserve the original noise distribution when ablating an input.
            context["student_family_noise_std"] = state["family"][
                self.split_rows["fit"]
            ].std(0, unbiased=False)
        targets = {"fit": self.fit_truth}
        if self.tune_truth is not None:
            targets["tune"] = self.tune_truth
        keys = state.get("keys")
        if keys is None:
            raise ValueError("The response environment requires trained teacher keys")
        if (
            keys.ndim != 2
            or keys.shape[1] == 0
            or len(keys) != len(self.split_rows["fit"])
        ):
            raise ValueError(
                "Teacher keys must have one nonempty row per FIT perturbation"
            )
        return ResponseEnvironment(
            layout,
            context,
            self.fit_view(state),
            self.episodes,
            keys,
            state["shift"],
            targets,
            self.offsets,
            self.mechanism_graph,
        )


def read_manifest(path: FileSource) -> InputManifest:
    with open_binary(path) as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 2:
        raise ValueError("Migrate the prepared inputs to schema 2 first")
    return cast(InputManifest, manifest)


@overload
def load_tensor_input(
    name: Literal["dependency"],
    path: FileSource,
    manifest: InputManifest,
    *,
    device: str = "cuda",
) -> DependencyState: ...


@overload
def load_tensor_input(
    name: Literal["response_data"],
    path: FileSource,
    manifest: InputManifest,
    *,
    device: str = "cuda",
) -> PreparedResponsePayload: ...


@overload
def load_tensor_input(
    name: Literal["cell_pool"],
    path: FileSource,
    manifest: InputManifest,
    *,
    device: str = "cuda",
) -> CellPoolPayload: ...


@overload
def load_tensor_input(
    name: str, path: FileSource, manifest: InputManifest, *, device: str = "cuda"
) -> object: ...


def load_tensor_input(
    name: str, path: FileSource, manifest: InputManifest, *, device: str = "cuda"
) -> object:
    return load_tensor_file(
        path, device=device, expected_sha256=manifest["files"][name]["sha256"]
    )


def load_response_data(
    path: FileSource, manifest: InputManifest, *, device: str = "cuda"
) -> PreparedResponseData:
    data = PreparedResponseData.from_payload(
        load_tensor_input("response_data", path, manifest, device=device)
    )
    fold = manifest["scope"].get("fit_fold")
    if fold is not None:
        from .fit_folds import validate_fold

        if type(fold) is not int:
            raise ValueError("Invalid FIT fold declaration")
        original = manifest["scope"].get("original_fold_fit")
        if original is not None:
            if not isinstance(original, list) or not all(
                isinstance(v, str) for v in original
            ):
                raise ValueError("Invalid restricted FIT membership")
            data.original_fold_fit = tuple(original)
        validate_fold(data.perturbations, fold, data.original_fold_fit)
        data.fit_fold = fold
    return data
