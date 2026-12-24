"""Preflight all categorical values against the matching private G source tree."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .recipe import DEFAULT, LEVELS, resolve
from .render import runtime, sources


def check(tree: Path, overrides: dict[str, float], level: int) -> str:
    c = resolve(overrides)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in (
            "lib/rico/domain/mil/graph_encoder.py",
            "lib/rico/domain/mil/graph_neighborhoods.py",
            "lib/rico/domain/mil/training.py",
            "lib/rico/domain/mil/inference.py",
            "lib/rico/domain/mil/inputs.py",
            "lib/rico/domain/mil/teacher.py",
            "lib/rico/domain/mil/retrieval.py",
            "lib/rico/loss/mil/objective.py",
            "lib/tune_mil.py",
            "arm/predict.py",
            "arm/step_layers.py",
            "arm/wide.py",
            "arm/raw_fit.py",
            "placement/hooks.py",
            "placement/response_init.py",
        ):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tree / name, root / name)
        sources(root, c, level, 32)
        runtime(root / "lib", c, level, 32)
        result = hashlib.sha256()
        for file in sorted(root.rglob("*.py")):
            compile(file.read_text(), str(file), "exec")
            result.update(file.read_bytes())
        return result.hexdigest()


def main(tree: Path) -> None:
    variants = {check(tree, DEFAULT, i) for i in range(6)}
    assert len(variants) == 6
    cases = [
        check(tree, {k: v}, 5)
        for k, values in LEVELS.items()
        for v in values
        if v != DEFAULT[k]
    ]
    assert len(set(cases) | variants) == len(cases) + 6
    for bad in (
        {"bad": 1},
        {"neighbors": 3},
        {"init_steps": 1.0},
        {"proxy_weight": float("nan")},
    ):
        try:
            resolve(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print(
        json.dumps(dict(levels=6, fields=len(LEVELS), changed=len(cases), rejected=4))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
