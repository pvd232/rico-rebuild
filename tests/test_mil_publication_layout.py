"""Publication boundaries: a current-model import must not load historical models."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_current_mil_import_does_not_load_archived_implementations():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from rico.domain.mil import model, training, inference, optimization, inputs
from rico.stages import mil
assert not hasattr(model, "predict_split")
assert not hasattr(model, "optimizers")
assert callable(inference.predict_split)
assert callable(optimization.optimizers)
assert not [n for n in sys.modules if n.startswith('rico.') and '.archive.' in n]
""",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=dict(
            os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")
        ),
    )
    assert result.returncode == 0, result.stderr


def test_archive_mapping_has_no_missing_or_duplicated_sources():
    root = Path(__file__).resolve().parents[1]
    archive = json.loads((root / "archive/migrations/ARCHIVE_MAP.json").read_text())
    moves = archive["moves"]
    workflows = set(
        subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                archive["workflow_archive_commit"],
                "--",
                ".github/workflows",
            ],
            cwd=root,
            text=True,
        ).splitlines()
    )
    assert not (root / ".github/workflows").exists()
    assert len(set(moves.values())) == len(moves)
    for old, new in moves.items():
        assert not (root / old).exists(), old
        if new.startswith(".github/workflows/"):
            assert new in workflows, new
        else:
            assert (root / new).is_file(), new
        assert "archive" in Path(new).parts
