"""Exercise RICO storage selection without registering or uploading artifacts."""

from pathlib import Path

import pytest
from viper.storage import workflow


@pytest.mark.parametrize("handoff", [False, True])
def test_rebuild_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handoff: bool
) -> None:
    bucket = "vp-7abedf2190d7f262fa7880e6b27ab921"
    config = (Path(__file__).parents[1] / "viper.toml").read_text()
    for key in ("VIPER_HF_REPOSITORY", "VIPER_STAGING_BUCKET", "VIPER_HF_TOKEN_SECRET"):
        monkeypatch.delenv(key, raising=False)
    if handoff:
        staging = "vp-stage-" + "a" * 32
        config = config.replace(bucket, staging)
        bucket = staging
        monkeypatch.setenv("VIPER_STAGING_BUCKET", bucket)
        monkeypatch.setenv("VIPER_HF_REPOSITORY", "pvd232/rico-rebuild-results")
    (tmp_path / "viper.toml").write_text(config)
    with workflow(tmp_path) as session:
        (target,) = session.targets
        assert target.destination.owner == "rico"
        assert target.destination.workspace == "rebuild"
        assert target.repository.provider == "gcs"
        assert target.repository.bucket == bucket
        assert target.repository.prefix == "viper"
    with workflow(tmp_path, destination="local") as local:
        assert not local.targets
