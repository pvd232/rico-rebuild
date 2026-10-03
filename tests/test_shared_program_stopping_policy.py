"""Business cases for the user-requested min-16, max-32 TUNE policy."""
from types import SimpleNamespace
from pathlib import Path
import copy,importlib.util
from rico.domain.shared_program.stopping import stop_reason


def recipe():
    return SimpleNamespace(minimum_passes=16,plateau_patience=8,negative_margin=.003,reference_curve=())


def first_stop(curve):
    return next((n for n in range(1,len(curve)+1) if stop_reason(curve[:n],recipe())),None)


def test_stationary_tune_stops_at_minimum_and_not_before():
    assert first_stop([.66]*32)==16
    assert stop_reason([.66]*16,recipe())=='tune_plateau'


def test_late_meaningful_gain_gets_eight_more_passes():
    curve=[.66]*14+[.661]*18
    assert first_stop(curve)==23


def test_continuing_meaningful_improvement_uses_full_budget():
    assert first_stop([.66+.0002*i for i in range(32)]) is None


def test_tiny_noise_does_not_extend_a_plateau():
    assert first_stop([.66,.66001]*16)==16


def test_historical_checkpoint_audit_rejects_later_recovery_and_preserves_receipt():
    path=Path(__file__).parents[1]/'tools/resume_tune_early_stopping.py'
    spec=importlib.util.spec_from_file_location('early_stopping_handoff',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=dict(label='example',config=vars(recipe())|{'plateau_patience':32},
        curve=[.66]*19+[.67]*13,selected_epoch=20,completed_passes=32,termination='budget_exhausted')
    original=copy.deepcopy(result);proof=module.audit(result)
    assert proof['would_stop_at']==16 and not proof['selected_checkpoint_unchanged']
    assert result==original
    result.update(curve=[.65]*7+[.66]*25,selected_epoch=8)
    assert module.audit(result)['selected_checkpoint_unchanged']
