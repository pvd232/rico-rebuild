"""Exercise the MIL teacher's NumPy cell-sampling state through its artifact loader."""

from pathlib import Path

import numpy as np
from viper.randomness import capture_main_process_rng
from viper.resume import (
    DataLoaderConfiguration,
    DataLoaderResumeState,
    ResumeState,
    save_resume_state,
)

from rico.artifact_loaders.resume_state import load
from rico.domain.mil.serialization import file_sha256


def test_teacher_sampling_state_loads_without_rewriting_bytes(tmp_path: Path):
    """Preserve counters and saved bytes while validating the native resume schema."""
    counters = np.array([1, 0, 4], dtype=np.int32)
    state = ResumeState(
        optimizer_state={"state": {}, "param_groups": []},
        main_process_rng=capture_main_process_rng({}, capture_legacy_global=True),
        dataloader=DataLoaderResumeState(
            configuration=DataLoaderConfiguration(workers=0),
            state_dict={"completed_epoch": 25, "pool_seen": counters},
        ),
    )
    path = tmp_path / "teacher_resume.pt"
    save_resume_state(path, state)
    digest = file_sha256(path)
    restored = load(path)
    assert restored.dataloader is not None
    np.testing.assert_array_equal(restored.dataloader.state_dict["pool_seen"], counters)
    assert restored.dataloader.state_dict["completed_epoch"] == 25
    assert file_sha256(path) == digest
