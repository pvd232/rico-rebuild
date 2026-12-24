"""VIPER experiment comparing GEM-residualized OT (R) and soft-GEM OT (S) on Model G (seed 123464)."""

from __future__ import annotations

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
from viper.metrics import metric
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
SEED = 123464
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


@build(config=BuildConfig)
def run_gpu_variants(context: StageContext[BuildConfig]) -> None:
    """Allocate L4 Spot, run R and S OT + Model G (seed 123464), collect artifacts, and delete VM."""
    ot_bytes = context.input_file("ot_variants").read_bytes()
    frozen_zip_bytes = context.input_file("frozen_zip").read_bytes()
    bundle = _build_remote_bundle(ot_bytes, frozen_zip_bytes)

    vm_info = _allocate_l4_vm()
    vm, instance_id, zone = vm_info["name"], vm_info["id"], vm_info["zone"]
    print(f"Allocated L4 Spot VM: {vm} ({instance_id}) in {zone}", flush=True)
    try:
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

python -u ../extra/ot_variants.py R
python -u ../extra/ot_variants.py S

for mode in R S; do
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
    export V2_ARM=G BAMI_FACTOR=b BAG="${{label}}" arm=b seed={SEED} key="b_{SEED}"
    export V2_OUT="$J/b_{SEED}"
    python -P -m variant "$J/work" "$V2_OUT" {SEED} mask256
    PYTHONPATH="$V2_OUT/lib:$PYTHONPATH" python -P -m arm.predict "b_{SEED}"
    (cd "b_{SEED}" && sha256sum *.json *.jsonl *.pt *.npz > receipt.sha)
    cd "$HOME/gem_exp/stage"
done

tar czf "$HOME/gem_exp/results.tgz" \
    run_R_0_1223_G/b_{SEED}/predictions.npz \
    run_R_0_1223_G/b_{SEED}/training.json \
    run_R_0_1223_G/b_{SEED}/replay.json \
    run_R_0_1223_G/b_{SEED}/receipt.sha \
    run_S_0_1223_G/b_{SEED}/predictions.npz \
    run_S_0_1223_G/b_{SEED}/training.json \
    run_S_0_1223_G/b_{SEED}/replay.json \
    run_S_0_1223_G/b_{SEED}/receipt.sha
echo "DONE_REMOTE"
"""
        out = _ssh(vm, zone, setup_and_run, stdin_bytes=bundle, timeout=5400)
        print(out.decode(errors="replace")[-1500:], flush=True)

        results_tgz = _ssh(vm, zone, "cat $HOME/gem_exp/results.tgz", timeout=300)
        with tarfile.open(fileobj=io.BytesIO(results_tgz), mode="r:gz") as tar:
            for mode in ("R", "S"):
                prefix = f"run_{mode}_0_1223_G/b_{SEED}"
                for src_name, out_name in (
                    ("predictions.npz", f"{mode.lower()}_predictions"),
                    ("training.json", f"{mode.lower()}_training"),
                    ("replay.json", f"{mode.lower()}_replay"),
                    ("receipt.sha", f"{mode.lower()}_receipt"),
                ):
                    member = tar.extractfile(f"{prefix}/{src_name}")
                    if member is None:
                        raise FileNotFoundError(f"Missing {prefix}/{src_name} in results.tgz")
                    context.outputs[out_name].write_bytes(member.read())
        context.outputs["vm_receipt"].write_text(
            json.dumps({"vm": vm, "instance_id": instance_id, "zone": zone, "seed": SEED}, indent=2)
        )
    finally:
        print(f"Cleaning up VM {vm} in {zone}...", flush=True)
        _delete_l4_vm(vm, zone)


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
def score_variants(context: StageContext[BuildConfig]) -> None:
    """Score R (gem_residualized_ot), S (soft_gem_ot), and unrestricted OT on TUNE/HOLD."""
    tune_bytes = context.input_file("tune").read_bytes()
    hold_bytes = context.input_file("hold").read_bytes()
    ot_bytes = context.input_file("ot_base").read_bytes()
    if _sha256_bytes(tune_bytes) != TUNE_SHA:
        raise ValueError("tune.npz hash mismatch")
    if _sha256_bytes(hold_bytes) != HOLD_SHA:
        raise ValueError("hold.npz hash mismatch")
    if _sha256_bytes(ot_bytes) != OT_SHA:
        raise ValueError("ot-123464.npz hash mismatch")

    r_npz = np.load(io.BytesIO(context.input_file("r_predictions").read_bytes()), allow_pickle=False)
    s_npz = np.load(io.BytesIO(context.input_file("s_predictions").read_bytes()), allow_pickle=False)
    o_npz = np.load(io.BytesIO(ot_bytes), allow_pickle=False)

    results: list[tuple[str, float]] = []
    summary: dict[str, dict[str, float]] = {}
    for split, raw_bytes in (("tune", tune_bytes), ("hold", hold_bytes)):
        target = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        truth = target["historical"]
        ids = target["perts"].astype(str).tolist()
        o_scores = _pearson_per_pert(_align(o_npz, split, ids), truth)
        r_scores = _pearson_per_pert(_align(r_npz, split, ids), truth)
        s_scores = _pearson_per_pert(_align(s_npz, split, ids), truth)

        summary[split] = {
            "unrestricted_ot": float(o_scores.mean()),
            "gem_residualized_ot": float(r_scores.mean()),
            "soft_gem_ot": float(s_scores.mean()),
            "r_minus_ot": float((r_scores - o_scores).mean()),
            "s_minus_ot": float((s_scores - o_scores).mean()),
            "r_wins": int((r_scores > o_scores).sum()),
            "s_wins": int((s_scores > o_scores).sum()),
            "n_perts": int(len(ids)),
        }
        for k, v in summary[split].items():
            results.append((f"{split}_{k}", float(v)))

    context.outputs["summary"].write_text(json.dumps(summary, indent=2))
    context.evaluate(pearson_delta_metric, tuple(results), epoch=16)


def main() -> None:
    ot_local = EXP_DIR / "ot-123464.npz"

    frozen_zip = GPU01_ZIP
    gpu_stage = stage(
        run_gpu_variants,
        stage_id="gem_ot_variants_gpu",
        inputs=(
            viper_input("ot_variants", path=str(EXP_DIR / "ot_variants.py"), data_role=DataRole.TRAIN),
            viper_input("frozen_zip", path=str(frozen_zip), data_role=DataRole.TRAIN),
        ),
        outputs={
            "r_predictions": output(relative_path="r_predictions.npz", data_role=DataRole.TRAIN),
            "r_training": output(relative_path="r_training.json", data_role=DataRole.TRAIN),
            "r_replay": output(relative_path="r_replay.json", data_role=DataRole.TRAIN),
            "r_receipt": output(relative_path="r_receipt.sha", data_role=DataRole.TRAIN),
            "s_predictions": output(relative_path="s_predictions.npz", data_role=DataRole.TRAIN),
            "s_training": output(relative_path="s_training.json", data_role=DataRole.TRAIN),
            "s_replay": output(relative_path="s_replay.json", data_role=DataRole.TRAIN),
            "s_receipt": output(relative_path="s_receipt.sha", data_role=DataRole.TRAIN),
            "vm_receipt": output(relative_path="vm_receipt.json", data_role=DataRole.TRAIN),
        },
        reuse="verified",
    )
    score_stage = stage(
        score_variants,
        stage_id="gem_ot_variants_score",
        inputs=(
            viper_input("r_predictions", source=gpu_stage.outputs["r_predictions"]),
            viper_input("s_predictions", source=gpu_stage.outputs["s_predictions"]),
            viper_input("tune", path=str(TUNE_NPZ), data_role=DataRole.TUNE),
            viper_input("hold", path=str(HOLD_NPZ), data_role=DataRole.TEST),
            viper_input("ot_base", path=str(ot_local), data_role=DataRole.TEST),
        ),
        outputs={"summary": output(relative_path="summary.json", data_role=DataRole.TEST)},
        computations=(pearson_delta_metric,),
        reuse="verified",
    )
    study = experiment(
        experiment_id="gem_ot_variants_20261223",
        variants=(
            variant(
                "r_s",
                stages=(gpu_stage, score_stage),
                estimator=score_stage.outputs["summary"],
            ),
        ),
        replicates=(replicate(seed=SEED),),
    )
    run = execution.run(plan(experiment=study, framework="torch"))
    verified = api.verify_run(run=run.path)
    print(f"Verified VIPER run: {verified.run_id}")
    print(run.outputs["summary"].read_text())


if __name__ == "__main__":
    main()
