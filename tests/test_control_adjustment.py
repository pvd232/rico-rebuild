"""Check a control-fitted transform is applied without refitting on targets."""

import numpy as np

from rico.domain.control_adjustment import _fit_scaler, apply_control_adjustment
from rico.domain.control_programs import _residualize_control_expression


def test_replayed_control_transform_and_target_application() -> None:
    rng = np.random.default_rng(17)
    x = rng.random((20, 6), dtype=np.float32)
    mito = rng.random(20, dtype=np.float32)
    ieg = rng.random(20, dtype=np.float32)
    mito[0] = np.nan
    residuals, beta, shifts = _residualize_control_expression(x, mito, ieg, "cpu")
    mito_mean, mito_scale = _fit_scaler(mito)
    ieg_mean, ieg_scale = _fit_scaler(ieg)
    means, scales = (mito_mean, ieg_mean), (mito_scale, ieg_scale)
    replay = apply_control_adjustment(x, mito, ieg, means, scales, beta, shifts).numpy()
    np.testing.assert_array_equal(replay, residuals)

    target = x[:3] * 2
    target_mito, target_ieg = mito[:3] + 3, ieg[:3] + 2
    design = np.column_stack(
        (
            (np.where(np.isnan(target_mito), mito_mean, target_mito) - mito_mean)
            / mito_scale,
            (target_ieg - ieg_mean) / ieg_scale,
            np.ones(3, dtype=np.float32),
        )
    ).astype(np.float32)
    expected = target - design @ beta + shifts
    adjusted = apply_control_adjustment(
        target, target_mito, target_ieg, means, scales, beta, shifts
    ).numpy()
    np.testing.assert_allclose(adjusted, expected, atol=1e-6)
