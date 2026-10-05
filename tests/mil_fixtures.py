"""Tensor-only fixtures for consumers that exercise FIT targets and priors."""

from __future__ import annotations

from typing import cast

import torch

from rico.domain.mil.inputs import EPISODE_FIELDS, PreparedRegulatoryEpisodes
from rico.domain.mil.tensors import DependencyState, EpisodesPayload
from tests.test_mil_graph_encoder import fixture


def prepared_episodes() -> PreparedRegulatoryEpisodes:
    _, resident = fixture()
    payload = cast(
        EpisodesPayload, {name: getattr(resident, name) for name in EPISODE_FIELDS}
    )
    return PreparedRegulatoryEpisodes(payload)


def dependency_state(rows: int, genes: int, width: int) -> DependencyState:
    return DependencyState(
        basis=torch.zeros(genes, width),
        encoder=torch.zeros(genes, width),
        family_frame={},
        response_frame={},
        anchor_frame={},
        memory=torch.zeros(rows, width),
        memory_mean=torch.zeros(width),
        memory_std=torch.ones(width),
        family=torch.zeros(rows, 64),
        family_target=torch.zeros(rows, 64),
        control_family=torch.zeros(rows, 64),
        control_model={},
        response_target=torch.zeros(rows, 64),
        anchor_target=torch.zeros(rows, 64),
        control={"fit": torch.zeros(rows, 64)},
        shift={"fit": torch.zeros(rows, genes)},
        anchors=torch.zeros(rows, 128),
        reliability=torch.ones(rows),
        reliability_raw=torch.ones(rows),
        graph_values=torch.zeros(rows, 64),
    )
