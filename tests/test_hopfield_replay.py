"""Checkpoint replay must survive grid edits and reject stale FIT weights."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from viper.stages import StageContext

from rico.domain.hopfield.asymmetric.retrieval import (
    REGIMES,
    EncoderLayout,
    calibrated_weights,
)
from rico.domain.hopfield.asymmetric.training import select_policy
from rico.domain.hopfield.model import HopfieldEncoder, restore_encoder
from rico.domain.mil.serialization import (
    file_sha256,
    load_tensor_file,
    save_tensor_file,
)
from rico.stages.hopfield.config import HopfieldCalibrationConfig, HopfieldTrainConfig
from rico.stages.hopfield.training import calibration_weights, train_encoder


def test_saved_policy_survives_grid_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing the search must leave both numeric and historical predictions intact."""
    sim = torch.tensor([[0.45, 0.7]])
    values = torch.tensor([[0.0, 1.0, 2.0], [2.0, 0.0, 1.0]])
    policy, prediction = select_policy(
        sim, values, torch.zeros(1, 3), values[:1], 1, counts=(2,)
    )
    path = tmp_path / "model.pt"
    save_tensor_file(path, {"policy": policy})
    monkeypatch.setitem(REGIMES, policy["regime"], {"fixed": 10.0})
    saved = load_tensor_file(path, device="cpu")["policy"]
    assert torch.equal(calibrated_weights(sim, saved) @ values, prediction)
    del saved["temperature"]
    assert torch.equal(calibrated_weights(sim, saved) @ values, prediction)


def test_saved_layout_checks_query_and_encoder_widths() -> None:
    """A wider Family query fits the outer two blocks of the same encoder."""
    query = torch.arange(12).reshape(2, 6).float()
    key = torch.ones(2, 3)
    layout = EncoderLayout.from_fit(query, key)
    assert torch.equal(
        layout.query(query), torch.cat((query[:, 3:], key * 0, query[:, :3]), dim=1)
    )
    assert torch.equal(layout.response(key), torch.cat((key * 0, key, key * 0), dim=1))
    saved = dict(
        layout=dict(family_width=6, key_width=3),
        hidden_dim=4,
        latent_dim=2,
        state_dict=HopfieldEncoder(layout.input_width, 4, 2).state_dict(),
    )
    assert restore_encoder(saved, "cpu")[1] == layout
    with pytest.raises(ValueError, match="Query width"):
        layout.query(key)
    with pytest.raises(ValueError, match="first layer"):
        restore_encoder(dict(saved, layout=dict(family_width=4, key_width=4)), "cpu")


def test_calibration_rejects_changed_fit_file_or_student(tmp_path: Path) -> None:
    """A replicate may change its training seed while retaining the FIT calibration."""
    fit = tmp_path / "fit.pt"
    save_tensor_file(fit, {"family_fit": torch.ones(3, 64)})
    path = tmp_path / "calibration.json"
    calibration = dict(
        settings=HopfieldCalibrationConfig().model_dump(),
        fit_only=True,
        input_sha256={
            name: file_sha256(fit) for name in ("fit_data", "keys", "teacher")
        },
        gradient_norms={"donor_kl": 2.0, "matched_gene_mse": 1.0},
        weights={"donor_kl": 1.0, "matched_gene_mse": 0.2},
    )
    path.write_text(json.dumps(calibration))
    config = HopfieldTrainConfig(seed=123458)
    assert calibration_weights(calibration, config).matched_gene_mse == 0.2
    fixed = HopfieldTrainConfig(objective="fixed", fixed_mse_weight=443.4873806627321)
    assert calibration_weights(calibration, fixed).matched_gene_mse == 443.4873806627321
    with pytest.raises(ValueError, match="fixed_mse_weight"):
        HopfieldTrainConfig(objective="fixed")
    with pytest.raises(ValueError, match="fixed_mse_weight"):
        HopfieldTrainConfig(objective="kl_only", fixed_mse_weight=1)
    with pytest.raises(ValueError, match="Missing FIT"):
        calibration_weights(dict(calibration, input_sha256={}), fixed)
    for field in (
        "training_temperature",
        "mse_gradient_ratio",
        "hidden_dim",
        "latent_dim",
        "calibration_seed",
    ):
        with pytest.raises(ValueError, match="calibration settings"):
            calibration_weights(calibration, config.model_copy(update={field: 1}))
    with pytest.raises(ValueError, match="input hashes"):
        calibration_weights(dict(calibration, input_sha256={}), config)
    save_tensor_file(fit, {"family_fit": torch.zeros(3, 64)})
    inputs = {"fit_data": fit, "calibration": path}
    context = cast(
        StageContext[HopfieldTrainConfig],
        SimpleNamespace(config=config, input_file=inputs.__getitem__),
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        train_encoder(context)


def test_explicit_temperature_grid_and_response_view() -> None:
    """Use the ordered rule supplied by the study and preserve both feature blocks."""
    from rico.domain.hopfield.asymmetric.retrieval import views

    config = HopfieldTrainConfig(
        candidate_counts=(2,), temperature_rules=(("test", {"fixed": 0.12}),)
    )
    values = torch.tensor([[1.0, 0.0, 2.0], [0.0, 2.0, 1.0]])
    assert config.temperature_rules and config.candidate_counts
    policy, _ = select_policy(
        torch.tensor([[0.5, 0.7]]),
        values,
        torch.zeros(1, 3),
        values[:1],
        1,
        counts=config.candidate_counts,
        regimes=dict(config.temperature_rules),
    )
    assert policy["temperature"] == {"fixed": 0.12}
    family = torch.ones(1, 64)
    assert torch.equal(
        views(family, 2 * family), torch.cat((family * 0, family * 2, family), dim=1)
    )
    with pytest.raises(ValueError):
        HopfieldTrainConfig(temperature_rules=(("bad", {"fixed": 0.0}),))
