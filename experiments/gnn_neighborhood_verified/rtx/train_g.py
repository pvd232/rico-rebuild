"""Build a private copy of the verified trainer before each measured fit."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from .recipe import SEEDS, resolve
from .render import runtime, sha, sources


def validate(job: Path) -> tuple[int, int, int, dict[str, float]]:
    trial = json.loads((job / "trial.json").read_text())
    level, stop, seed = trial["level"], trial["stop"], trial["seed"]
    if not all(
        (
            seed in SEEDS,
            level in range(6),
            stop in (1, 4, 8, 12, 16, 20, 24, 28, 32),
            os.environ["V2_ARM"] == "G",
            os.environ["BAMI_FACTOR"] == "b",
            trial["commit"] == os.environ["G_COMMIT"],
        )
    ):
        raise ValueError(trial)
    c = resolve(trial["recipe"])
    if c != trial["recipe"]:
        raise ValueError("incomplete recipe")
    anchor = json.loads(
        (Path(os.environ["G_ROOT"]) / "expected-spec.json").read_text()
    )["patches"]
    for rel in [
        "arm/step_layers",
        "arm/raw_fit",
        "arm/wide",
        "placement/hooks",
        "placement/response_init",
    ]:
        if sha(job / (rel + ".py")) != anchor[Path(rel).name]:
            raise ValueError(rel)
    return level, stop, seed, c


def main() -> None:
    job = Path.cwd()
    level, stop, seed, c = validate(job)
    sources(job, c, level, stop)
    from importlib import import_module

    raw_fit = import_module("arm.raw_fit")
    integrate = import_module("placement.integrate")
    prepare = raw_fit.prepare

    def generate(arm: str, folder: Path, source: Path) -> dict[str, Any]:
        hashes = prepare(arm, folder, source)
        lib = folder / "lib"
        integrate.install(lib / "rico/domain/mil", hashes)
        expected = json.loads(
            (Path(os.environ["G_ROOT"]) / "expected-spec.json").read_text()
        )["patches"]
        checked = {"raw_fit", "step_layers", "wide", "hooks", "response_init"}
        if set(expected) != set(hashes):
            raise ValueError("different generated manifest")
        for key in expected.keys() - checked:
            if hashes[key] != expected[key]:
                raise ValueError(("unexpected generated code", key))
        runtime(lib, c, level, stop)
        for file in lib.rglob("*.py"):
            hashes[str(file.relative_to(folder))] = sha(file)
            if file.stem in expected:
                hashes[file.stem] = sha(file)
        for base in ["arm", "placement"]:
            for file in (job / base).rglob("*.py"):
                hashes[str(file.relative_to(job))] = sha(file)
        return hashes

    setattr(raw_fit, "prepare", generate)
    sys.argv = [
        "raw_fit",
        str(job / "work"),
        os.environ["V2_OUT"],
        str(seed),
        "mask256",
    ]
    raw_fit.main()


if __name__ == "__main__":
    main()
