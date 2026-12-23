"""Matched Soft-GEM OT penalty sweep; one GPU worker and one OT bank per penalty."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from viper import api, execution
from viper.authoring import experiment, plan, replicate, stage, variant
from viper.authoring import input as viper_input
from viper.config import BuildConfig
from viper.metrics import metric, measure
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

EXP_DIR = Path("experiments/gem_ot_variants_20261223")
STAGE_DIR = Path.home() / "Library/Application Support/RICO/info-1223/stage"
GPU01_ZIP = EXP_DIR / "inputs/gpu01.zip"
TUNE_NPZ = EXP_DIR / "inputs/tune.npz"
HOLD_NPZ = EXP_DIR / "inputs/hold.npz"
OT_GCS = (
    "gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/"
    "rico-info-1223/vp-gpu-1798016981-210799135731690/run_original_G/b_123464/predictions.npz"
)
OT_SHA = "83a79b3e8d3c366b2dc6c02aca0f655c32afd114eb9a3173f49b3521b347ab2d"
COORDS_SHA = "f220ac1712964525fef31ddfd9d5270b1f9eb1e1b48c6e038d8fc6945501ce68"
OBSERVED_SHA = "4fb2ef871196224576a7a5be7b4644bc4727f829f4d36582dab17e7e12e5026c"
AXIS_SHA = "d8e359e7b43660f9938e376b5bb57af15988e420dae7745a6055424e355680b4"
TUNE_SHA = "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d"
HOLD_SHA = "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8"
RECO_GCS = (
    "gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/"
    "rico-info-1223"
)
SEEDS = (123464, 123465, 123466)
PENALTIES = (0.0, 0.125, 0.25, 0.5)
# Existing idle workers verified from the interrupted allocation.
PREALLOCATED = {
    0.0: {"name": "vp-gpu-1798069705-256541636142770", "id": "1282491591411491646", "zone": "asia-northeast1-b"},
    0.125: {"name": "vp-gpu-1798069725-181463451164393", "id": "4696740319692186383", "zone": "asia-east1-a"},
    0.25: {"name": "vp-gpu-1798069744-94998114728739", "id": "1679618582725649180", "zone": "asia-northeast3-a"},
}
SWEEP_DIR = Path("experiments/soft_gem_sweep_20261223")
REGIONS = ("asia-northeast1", "asia-east1", "asia-northeast3")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_path(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _allocate_l4_vm() -> dict[str, str]:
    last_err = ""
    for region in REGIONS:
        proc = subprocess.run(
            [
                "vp",
                "gpu",
                "--bare",
                "--machine",
                "g4-standard-48",
                "--spot",
                "--duration",
                "2h",
                "--ssh",
                "--gcp",
                "jep-casanare-03",
                "--json",
                "--region",
                region,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info = json.loads(proc.stdout)
            return {
                "name": str(info["name"]),
                "id": str(info["id"]),
                "zone": str(info["zone"]),
            }
        last_err = proc.stderr.strip() or proc.stdout.strip()
    raise RuntimeError(f"Failed to allocate L4 Spot VM: {last_err[-2000:]}")


def _delete_l4_vm(vm: str, zone: str) -> None:
    subprocess.run(
        [
            "gcloud",
            "--account=pvd2112@columbia.edu",
            "--project=jep-casanare-03",
            "compute",
            "instances",
            "delete",
            vm,
            f"--zone={zone}",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _ssh(vm: str, zone: str, script: str, *, stdin_bytes: bytes | None = None, timeout: int = 3600) -> bytes:
    proc = subprocess.run(
        [
            "gcloud",
            "compute",
            "ssh",
            f"machina@{vm}",
            "--tunnel-through-iap",
            "--project=jep-casanare-03",
            f"--zone={zone}",
            "--ssh-flag=-T",
            "--account=pvd2112@columbia.edu",
            "--command=bash -c " + shlex.quote(script),
        ],
        input=stdin_bytes,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode(errors="replace")[-4000:]
        stdout = proc.stdout.decode(errors="replace")[-2000:]
        raise RuntimeError(f"Remote command failed ({proc.returncode}):\n{stderr}\n{stdout}")
    return proc.stdout


def _build_remote_bundle(ot_variants_bytes: bytes, frozen_zip_bytes: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for item in sorted(STAGE_DIR.rglob("*")):
            if item.is_file():
                rel = item.relative_to(STAGE_DIR)
                tar.add(item, arcname=f"stage/{rel}")
        with zipfile.ZipFile(io.BytesIO(frozen_zip_bytes)) as zf:
            for name in zf.namelist():
                if name in ("variant.py", "otrebuild.py") or (
                    name.startswith("placement/") and name.endswith(".py")
                ):
                    raw = zf.read(name)
                    if name == "otrebuild.py":
                        text = raw.decode()
                        text = text.replace(
                            "assert anchor in ['W','M']",
                            "assert anchor in ['W','M','R','S']",
                        )
                        raw = text.encode()
                    info = tarfile.TarInfo(f"extra/{name}")
                    info.size = len(raw)
                    info.mode = 0o600
                    tar.addfile(info, io.BytesIO(raw))
        info = tarfile.TarInfo("extra/ot_variants.py")
        info.size = len(ot_variants_bytes)
        info.mode = 0o600
        tar.addfile(info, io.BytesIO(ot_variants_bytes))
    return buf.getvalue()


def run_penalty(penalty: float, bundle: bytes, results_path: Path, receipt_path: Path) -> None:
    """Build one OT bank and fit all three matched seeds on one RTX worker."""

    vm_info = PREALLOCATED.get(penalty) or _allocate_l4_vm()
    vm, instance_id, zone = vm_info["name"], vm_info["id"], vm_info["zone"]
    try:
        print(f"Allocated RTX Spot VM: {vm} ({instance_id}) in {zone}; penalty={penalty}", flush=True)
        setup_and_run = f"""set -euo pipefail
umask 077
test "$(hostname -s)" = {vm}
nvidia-smi -L | grep 'RTX PRO 6000'
mkdir -p "$HOME/gem_exp"
cd "$HOME/gem_exp"
tar xzf -
cd stage
export VM={vm} INSTANCE={instance_id} ZONE={zone}
bash hydrate.sh
base="$PWD"
source env.sh
export CLOUDSDK_CONFIG="$PWD/gcloud"
unset GOOGLE_APPLICATION_CREDENTIALS CLOUDSDK_AUTH_ACCESS_TOKEN CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT
gc() {{ gcloud --account=vp-worker@jep-casanare-03.iam.gserviceaccount.com --project=jep-casanare-03 storage "$@"; }}
gc cp -q "{RECO_GCS}/observed.npy" observed.npy
gc cp -q "{RECO_GCS}/coords.npy" coords.npy
gc cp -q "{RECO_GCS}/axis.npz" axis.npz
echo '{COORDS_SHA}  coords.npy' | sha256sum -c -
echo '{OBSERVED_SHA}  observed.npy' | sha256sum -c -
echo '{AXIS_SHA}  axis.npz' | sha256sum -c -

python -u ../extra/ot_variants.py S {penalty}

for mode in S; do
    label="${{mode}}_0_1223"
    python -u ../extra/otrebuild.py "$label" "$mode" 0 0
    export J="$PWD/run_${{label}}_G"
    mkdir -p "$J"
    cp -a string/arm "$J/arm"
    cp -a ../extra/placement "$J/placement"
    cp ../extra/variant.py "$J/variant.py"
    ln -s "$PWD/$label/work" "$J/work"
    cp "$label/noise.npz" "$J/arm/noise.npz"
    python - "$J" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
init = root / "placement/response_init.py"
source = init.read_text()
for before, after in (
    ("x.detach().cpu().double()", "x.detach().double()"),
    ("y.detach().cpu().double()", "y.detach().double()"),
    ("x.cpu().double() @ w.cpu().double()", "x.double() @ w.double()"),
):
    if source.count(before) == 1:
        source = source.replace(before, after)
init.write_text(source)
prediction = root / "arm/predict.py"
psrc = prediction.read_text()
before = "        outputs[split]=torch.cat(parts).cpu().numpy()"
if psrc.count(before) == 1:
    prediction.write_text(psrc.replace(before, '        outputs[split+"_raw"]=out\\n' + before))
PY
    stage_root="$PWD"
    cd "$J"
    export PYTHONPATH="$J:$P:$P/src:$stage_root"
    for SEED in {" ".join(map(str, SEEDS))}; do
    export V2_ARM=G BAMI_FACTOR=b BAG="${{label}}" arm=b seed=$SEED key="b_$SEED"
    export V2_OUT="$J/b_$SEED"
    python -P -m variant "$J/work" "$V2_OUT" "$SEED" mask256
    PYTHONPATH="$V2_OUT/lib:$PYTHONPATH" python -P -m arm.predict "b_$SEED"
    (cd "b_$SEED" && sha256sum *.json *.jsonl *.pt *.npz > receipt.sha)
    done
    cd "$HOME/gem_exp/stage"
done

tar czf "$HOME/gem_exp/results.tgz" run_S_0_1223_G/b_*/predictions.npz run_S_0_1223_G/b_*/training.json run_S_0_1223_G/b_*/replay.json run_S_0_1223_G/b_*/receipt.sha
echo "DONE_REMOTE"
"""
        out = _ssh(vm, zone, setup_and_run, stdin_bytes=bundle, timeout=5400)
        print(out.decode(errors="replace")[-1500:], flush=True)

        results_tgz = _ssh(vm, zone, "cat $HOME/gem_exp/results.tgz", timeout=300)
        with tarfile.open(fileobj=io.BytesIO(results_tgz), mode="r:gz") as tar:
            for seed in SEEDS:
                prefix = f"run_S_0_1223_G/b_{seed}"
                raw = tar.extractfile(f"{prefix}/predictions.npz").read()
                receipt = tar.extractfile(f"{prefix}/receipt.sha").read().decode()
                expected = [line.split()[0] for line in receipt.splitlines() if line.split()[-1] == "predictions.npz"]
                if expected != [_sha256_bytes(raw)]:
                    raise ValueError("prediction receipt mismatch")
        results_path.write_bytes(results_tgz)
        receipt_path.write_text(json.dumps({"vm": vm, "instance_id": instance_id, "zone": zone, "penalty": penalty, "seeds": SEEDS}, indent=2))
    finally:
        print(f"Cleaning up VM {vm} in {zone}...", flush=True)
        _delete_l4_vm(vm, zone)


@build(config=BuildConfig)
def run_sweep(context: StageContext[BuildConfig]) -> None:
    bundle = context.input_file("bundle").read_bytes()
    def collect(penalty):
        key = f"p{PENALTIES.index(penalty)}"
        run_penalty(penalty, bundle, context.outputs[key], context.outputs[key + "_receipt"])
        print("COMPLETED", penalty, flush=True)
    with ThreadPoolExecutor(max_workers=len(PENALTIES)) as pool:
        jobs = [pool.submit(collect, p) for p in PENALTIES]
        for job in jobs:
            job.result()


@metric(metric_id="pearson_delta")
def pearson_delta_metric(scores: tuple[tuple[str, float], ...]) -> dict[str, float]:
    """Record TUNE and HOLD Pearson delta for R, S, and unrestricted OT."""
    return dict(scores)


def _pearson_per_pert(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    p = pred.astype(np.float64) - pred.astype(np.float64).mean(axis=-1, keepdims=True)
    t = truth.astype(np.float64) - truth.astype(np.float64).mean(axis=-1, keepdims=True)
    p_norm = p / np.linalg.norm(p, axis=-1, keepdims=True).clip(min=1e-12)
    t_norm = t / np.linalg.norm(t, axis=-1, keepdims=True).clip(min=1e-12)
    return (p_norm * t_norm).sum(axis=-1)


def _align(archive: np.lib.npyio.NpzFile, split: str, ids: list[str]) -> np.ndarray:
    names = archive[split + "_names"].astype(str).tolist()
    index = {name: row for row, name in enumerate(names)}
    return archive[split][[index[name] for name in ids]]


@build(config=BuildConfig)
def score_sweep(context: StageContext[BuildConfig]) -> None:
    splits = {}
    for split, digest in (("tune", TUNE_SHA), ("hold", HOLD_SHA)):
        raw = context.input_file(split).read_bytes()
        if _sha256_bytes(raw) != digest:
            raise ValueError(f"{split} digest mismatch")
        with np.load(io.BytesIO(raw), allow_pickle=False) as target:
            splits[split] = (target["historical"], target["perts"].astype(str).tolist())
    scores = {}
    for index, penalty in enumerate(PENALTIES):
        rows = {}
        with tarfile.open(fileobj=io.BytesIO(context.input_file(f"p{index}").read_bytes()), mode="r:gz") as tar:
            for seed in SEEDS:
                prefix = f"run_S_0_1223_G/b_{seed}"
                raw = tar.extractfile(f"{prefix}/predictions.npz").read()
                receipt = tar.extractfile(f"{prefix}/receipt.sha").read().decode()
                expected = [line.split()[0] for line in receipt.splitlines() if line.split()[-1] == "predictions.npz"]
                if expected != [_sha256_bytes(raw)]:
                    raise ValueError("prediction receipt mismatch")
                with np.load(io.BytesIO(raw), allow_pickle=False) as prediction:
                    rows[str(seed)] = {
                        split: float(_pearson_per_pert(_align(prediction, split, ids), truth).mean())
                        for split, (truth, ids) in splits.items()
                    }
        scores[str(penalty)] = rows
    means = {p: {split: float(np.mean([r[split] for r in rows.values()])) for split in splits} for p, rows in scores.items()}
    best = max(means, key=lambda p: means[p]["tune"])
    summary = {"scores": scores, "means": means, "selected_on_tune": best}
    context.outputs["summary"].write_text(json.dumps(summary, indent=2))
    values = [(f"penalty_{p}_seed_{seed}_{split}", val)
              for p, rows in scores.items() for seed, row in rows.items() for split, val in row.items()]
    values.extend((f"penalty_{p}_mean_{split}", value) for p, row in means.items() for split, value in row.items())
    context.evaluate(pearson_delta_metric, tuple(values), epoch=16)


def main() -> None:
    names = tuple(f"p{i}" for i in range(len(PENALTIES)))
    gpu = stage(run_sweep, stage_id="soft_gem_sweep_gpu",
        inputs=(viper_input("bundle", path=str(SWEEP_DIR / "source_bundle.tgz"), data_role=DataRole.TRAIN),),
        outputs={k: output(relative_path=k + ext, data_role=DataRole.TRAIN)
                 for i in names for k, ext in ((i, ".tgz"), (i + "_receipt", ".json"))},
        reuse="verified")
    score = stage(score_sweep, stage_id="soft_gem_sweep_score",
        inputs=tuple(viper_input(k, source=gpu.outputs[k]) for k in names) + (
            viper_input("tune", path=str(TUNE_NPZ), data_role=DataRole.TUNE),
            viper_input("hold", path=str(HOLD_NPZ), data_role=DataRole.TEST)),
        outputs={"summary": output(relative_path="summary.json", data_role=DataRole.TEST)},
        computations=(measure(pearson_delta_metric),), reuse="verified")
    study = experiment(experiment_id="soft_gem_sweep_retry_20261223",
        variants=(variant("four_penalties", stages=(gpu, score), estimator=score.outputs["summary"]),),
        replicates=(replicate(seed=SEEDS[0]),))
    run = execution.run(plan(experiment=study, framework="torch"))
    verified = api.verify_run(run=run.path)
    print(f"Verified VIPER run: {verified.run_id}")
    print(run.outputs["summary"].read_text())


if __name__ == "__main__":
    main()
