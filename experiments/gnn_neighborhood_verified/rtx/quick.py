"""Check the combined worker against a verified prefix without refitting the control."""

import json
import os
from pathlib import Path
from typing import Any

from .bench import CODE, COMMIT, DEFAULT, ROOT, RUN, read, require, rows, run, save, sha

PRIOR = "6a761f0dacf6f024b318b08a4c5855cbb51d00bb"


def main() -> None:
    import subprocess

    subprocess.run(["sha256sum", "-c", "bundle.sha", "--quiet"], cwd=CODE, check=True)
    require(
        (CODE / "revision").read_text().strip() == COMMIT
        and (ROOT / "inputs.checked").exists(),
        "bundle",
    )
    old = ROOT / "runs" / PRIOR
    ref = old / "g0"
    base = ref / "b_123465"
    ctl = read(ref / "pass.json")
    require(
        ctl["trial"]
        == dict(seed=123465, level=0, recipe=DEFAULT, commit=PRIOR, stop=32),
        "reference",
    )
    require(sha(base / "receipt.sha") == ctl["result"]["receipt"], "reference manifest")
    subprocess.run(["sha256sum", "-c", "receipt.sha", "--quiet"], cwd=base, check=True)
    original = ROOT / ("old-" + PRIOR)
    subprocess.run(
        ["sha256sum", "-c", "bundle.sha", "--quiet"], cwd=original, check=True
    )
    for file in ["recipe.py", "fit.sh", "render.py"]:
        require(sha(original / file) == sha(CODE / file), file)
    require(
        (original / "fastpath.py")
        .read_text()
        .replace(
            'commit=os.environ["G_COMMIT"],',
            'commit=os.environ.get("G_TEACHER_ORIGIN", os.environ["G_COMMIT"]),',
        )
        == (CODE / "fastpath.py").read_text(),
        "teacher source",
    )
    RUN.mkdir(exist_ok=True, parents=True)
    cache = RUN / "cache-combined"
    if not cache.exists():
        cache.symlink_to(old / "cache-g0")
    os.environ["G_TEACHER_ORIGIN"] = PRIOR
    run("combined", 5, 1, DEFAULT, 123465, "combined")
    trial = RUN / "combined"
    test = trial / "b_123465"
    result = dict(
        reference=PRIOR,
        commit=COMMIT,
        combined=read(trial / "pass.json"),
        **compare_prefix(base, test),
    )
    save(RUN / "prefix.json", result)
    print("VERIFIED", json.dumps(result, sort_keys=True))


def compare_prefix(base: Path, test: Path) -> dict[str, Any]:
    a = rows(base / "steps.jsonl")[:14]
    b = rows(test / "steps.jsonl")
    require(len(a) == len(b) == 14, "prefix")
    keys = [
        "rows",
        "hidden",
        "noise",
        "rng",
        "rng_end",
        "step",
        "n",
        "hidden_retrieval_max",
        "losses",
        "weighted",
        "rate_by_role",
        "total",
        "preclip",
        "clip",
    ]
    for x, y in zip(a, b, strict=True):
        for k in keys + (
            ["gradient", "updated", "delta", "blocks"] if x["step"] == 1 else []
        ):
            require(x[k] == y[k], (k, x["step"]))
    for file in ("initial.pt", "target.pt", "teacher.pt", "init.json", "epoch1.npz"):
        require(sha(base / file) == sha(test / file), file)
    require(
        rows(base / "epochs.jsonl")[0] == rows(test / "epochs.jsonl")[0],
        "teacher draws and TUNE",
    )
    require(
        read(base / "training.json")["teacher_history"][:26]
        == read(test / "training.json")["teacher_history"],
        "teacher",
    )
    return dict(
        matched_step_fields=keys,
        reference_student_s=sum(x["seconds"] for x in a),
        reference_epoch_s=read(base / "training.json")["history"][0]["pass_seconds"],
        matched_probes=[1],
        epoch1_sha256=sha(base / "epoch1.npz"),
        passed=True,
    )


if __name__ == "__main__":
    main()
