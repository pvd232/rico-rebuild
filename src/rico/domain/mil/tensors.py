"""Named tensor fields at the prepared-input and graph boundaries."""

from __future__ import annotations

from typing import NotRequired, Protocol, TypedDict

import numpy as np
from torch import Tensor

Edge = tuple[Tensor, Tensor, Tensor, Tensor]
ArrayEdge = tuple[np.ndarray, np.ndarray, np.ndarray]
TensorTable = tuple[Tensor, Tensor]


class GraphPlan(TypedDict):
    nodes: np.ndarray
    first: np.ndarray
    root: int
    edges: tuple[
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ]


class PackedEdges(TypedDict):
    src: Tensor
    dst: Tensor
    relation: Tensor
    prior: Tensor
    log_prior: Tensor
    pair: Tensor
    present: Tensor
    source_count: int
    target_count: int
    active: tuple[bool, ...]


class GraphPack(TypedDict):
    seed: Tensor
    text: Tensor
    nodes: Tensor
    owner: Tensor
    first: Tensor
    root_first: Tensor
    region_positions: Tensor
    packed_edges: NotRequired[list[PackedEdges]]
    edges: NotRequired[list[list[Edge]]]
    unique_regions: NotRequired[Tensor]
    inverse_regions: NotRequired[Tensor]


class GraphDescriptor(TypedDict):
    roots: Tensor
    hidden: Tensor | None
    values: NotRequired[Tensor | None]
    pack_chunk: NotRequired[int]
    packs: NotRequired[list[GraphPack]]
    similarity: NotRequired[Tensor]


class ProxyGeometry(TypedDict):
    similarity: Tensor
    family_sha256: str
    graph_values_sha256: str


class ProxySettings(TypedDict):
    """Graph prediction rule saved alongside the FIT response values."""

    neighbors: int
    temperature: float
    hidden_fraction: float


class DependencyState(TypedDict):
    identity_encoder: NotRequired[str]
    off_basis: NotRequired[dict[str, Tensor] | None]
    proxy_settings: NotRequired[ProxySettings]
    basis: Tensor
    encoder: Tensor
    family_frame: dict[str, Tensor]
    response_frame: dict[str, Tensor]
    anchor_frame: dict[str, Tensor]
    memory: Tensor
    memory_mean: Tensor
    memory_std: Tensor
    family: Tensor
    family_target: Tensor
    control_family: Tensor
    control_model: dict[str, Tensor]
    response_target: Tensor
    anchor_target: Tensor
    control: dict[str, Tensor]
    shift: dict[str, Tensor]
    anchors: Tensor
    reliability: Tensor
    reliability_raw: Tensor
    graph_values: Tensor
    keys: NotRequired[Tensor]
    proxy_family: NotRequired[Tensor]
    student_family: NotRequired[Tensor]
    student_family_intervention: NotRequired[dict[str, object]]


class ResponseContext(TypedDict):
    off_basis: NotRequired[dict[str, Tensor] | None]
    memory: Tensor
    decoder: Tensor
    student_features: dict[str, Tensor]
    graph: dict[str, GraphDescriptor]
    perts: dict[str, list[str]]
    student_family_noise_std: NotRequired[Tensor]


class FileIdentity(TypedDict):
    sha256: str
    bytes: int
    path: NotRequired[str]


class InputManifest(TypedDict):
    schema_version: int
    files: dict[str, FileIdentity]
    scope: dict[str, object]


class TeacherEpoch(TypedDict):
    epoch: int
    losses: dict[str, float]


class TeacherCheckpoint(TypedDict):
    teacher: dict[str, Tensor]
    optimizer: dict[str, object]
    keys: Tensor
    pool_seen: Tensor | np.ndarray
    history: list[TeacherEpoch]
    initial_sha256: str
    seed: int
    epochs: int
    settings: dict[str, object]
    input_sha256: NotRequired[dict[str, str]]


class PredictorEpoch(TypedDict):
    losses: dict[str, float]
    stream_sha256: str
    learning_rate_multiplier: float
    epoch: NotRequired[int]
    metrics: NotRequired[dict[str, float]]
    split: NotRequired[str]
    pass_seconds: NotRequired[float]
    field_gradient_norm_first_batch: NotRequired[list[list[float]]]
    predictor_peak_vram_bytes: NotRequired[int]


class TrainingSnapshot(TypedDict):
    schema_version: int
    completed_epoch: int
    completed_teacher_epochs: int
    gene_temperature_multiplier: float
    model: dict[str, Tensor]
    optimizer: dict[str, object]
    gain_optimizer: dict[str, object]
    teacher: dict[str, Tensor]
    teacher_optimizer: dict[str, object]
    dependency: DependencyState
    pool_seen: Tensor
    seed: int
    propagation_depth: int
    architecture: dict[str, object]


class EpisodesPayload(TypedDict):
    n: int
    row: Tensor
    values: Tensor
    similarity: Tensor
    roots: dict[str, Tensor]
    text: Tensor
    regulatory: RegulatoryAssets
    gene_count: int
    region_count: int
    node_table: TensorTable
    first_table: TensorTable
    root_table: Tensor
    edge_tables: list[tuple[tuple[Tensor, ...], Tensor]]
    active_relations: list[tuple[bool, ...]]


class PreparedDataFields(TypedDict):
    response_deltas: Tensor
    fit_truth: Tensor
    fit_loss_targets: Tensor
    identity: Tensor
    split_rows: dict[str, Tensor]
    perturbations: dict[str, list[str]]
    gene_ids: list[str]
    episodes: EpisodesPayload
    templates: dict[str, GraphDescriptor]
    mechanism_graph: dict[str, Tensor | list[str]]
    normalized_responses: Tensor
    gene_mse_scale: Tensor
    interaction_scalar: float
    offsets: dict[str, int]


class PreparedResponsePayload(TypedDict):
    schema_version: int
    data: PreparedDataFields


class CellPoolPayload(TypedDict):
    values: Tensor
    offsets: Tensor
    farthest: dict[int, Tensor]


class RegulatoryAssets(TypedDict):
    profiles: Tensor
    element_profiles: Tensor
    measured: Tensor
    availability: Tensor
    occupancy_profiles: Tensor
    context_occupancy_profiles: Tensor
    occupancy_region: Tensor
    occupancy_gene: Tensor
    edge_regions: Tensor
    edge_genes: Tensor
    edge_features: Tensor
    region_log_length: Tensor
    hgnc_ids: list[str]


class EpisodeCompiler(Protocol):
    values: Tensor
    regulatory: RegulatoryAssets
    gene_count: int
    region_count: int

    def prepare(
        self, roots: Tensor, hidden: Tensor | None = None, values: Tensor | None = None
    ) -> GraphPack: ...
    def reference_fields(self, pack: GraphPack) -> GraphPack: ...
