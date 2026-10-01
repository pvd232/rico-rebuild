"""Resident, resumable preparation, training and prediction for two new pass8 seeds."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from run_final_ablations_resident import emit, supervise, EXPECTED_CODE_HASH, STAGE_SECONDS

CONFIG = Path("configs/final_rico_pass8_multiseed_20261001.json")


def worker(a):
    emit("STAGE", phase="environment", seed=a.seed)
    import numpy as np
    import torch
    import run_final_ablations as f
    from evaluate_final_pass8_hold import predict_split
    tick = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    assert a.seed in cfg["new_seeds"] and a.through == cfg["passes"] == 8
    assert f.code_hash() == cfg["scientific_code_sha256"] == EXPECTED_CODE_HASH
    config_hash = f.sha(CONFIG)
    full_plan = json.loads(f.PLAN.read_text())
    plan = dict(full_plan, arms=[s for s in full_plan["arms"] if s["id"] in cfg["arms"]])
    assert [s["id"] for s in plan["arms"]] == cfg["arms"] == ["A3"]
    if a.arms:
        assert a.arms.split(",") == cfg["arms"]
    a.folder = a.out/("s"+str(a.seed))
    a.folder.mkdir(parents=True,exist_ok=True)
    progress_path = a.folder/"multiseed_progress.json"
    if progress_path.exists():
        old = json.loads(progress_path.read_text())
        assert old["config_sha256"] == config_hash and old["seed"] == a.seed
    env = f.load_environment()
    idx = torch.randperm(len(env[5]),device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(142161))[:128]
    monitor = (idx,f.prepare(env[4],env[4].roots["fit"][idx]))

    def record(status, **extra):
        rows = []
        for arm in cfg["arms"]:
            path = a.folder/arm/"training.json"
            if path.exists():
                r = json.loads(path.read_text())
                rows.append(dict(arm=arm,epoch=r["epoch"],
                    training_seconds=sum(h["training_seconds"] for h in r["history"])))
        result = dict(status=status, seed=a.seed, target_pass=8, rows=rows,
            environment_loads_this_process=1, config_sha256=config_hash,
            scientific_code_sha256=f.code_hash(), driver_sha256=f.sha(Path(__file__)),
            elapsed_seconds=time.perf_counter()-tick, HOLD_outcome_access=False,
            run_id=os.environ["GITHUB_RUN_ID"], source_revision=os.environ["GITHUB_SHA"], **extra)
        f.fresh.write(progress_path,result)
        emit("PROGRESS",**result)

    def stage(phase, **extra):
        if time.time()+STAGE_SECONDS >= a.deadline:
            record("time_cap", next_phase=phase)
            raise SystemExit(124)
        emit("STAGE",phase=phase,seed=a.seed,**extra)

    stage("fresh_common")
    f.common_stage(a,env,monitor)
    reference = json.loads((a.out/"s123460/manifest.json").read_text())
    manifest = json.loads((a.folder/"manifest.json").read_text())
    assert manifest["family_sha256"] == reference["family_sha256"]
    assert manifest["initial_receipt"]["common_core_sha256"] != reference["initial_receipt"]["common_core_sha256"]
    common = torch.load(a.folder/"common.pt",map_location="cpu",weights_only=True)
    assets = torch.load(a.folder/"assets.pt",map_location="cuda",weights_only=True)
    assert common["seed"] == a.seed and common["training_updates"] == 0
    for spec in plan["arms"]:
        stage("initialize",arm=spec["id"])
        a.armdir = a.folder/spec["id"]
        a.armdir.mkdir(exist_ok=True)
        f.initialize_arm(a,env,monitor,common,assets,spec)
        gc.collect()
    f.target_stage(a,plan)
    target = json.loads((a.folder/"calibration_target.json").read_text())["target"]
    assert abs(target-cfg["initial_program_influence"]) < 1e-10
    for spec in plan["arms"]:
        a.armdir = a.folder/spec["id"]
        gate_path = a.armdir/"integration.json"
        if gate_path.exists():
            gate=json.loads(gate_path.read_text())
            assert gate["passed"] and gate["code_hash"] == f.code_hash()
            continue
        stage("integration",arm=spec["id"])
        f.integration(a,env,monitor,common,assets,spec)
        gc.collect()
    record("preflight_passed",common_sha256=f.sha(a.folder/"common.pt"),
           initial_program_influence=target)

    for through in (1,2,4,6,8):
        for spec in plan["arms"]:
            a.armdir = a.folder/spec["id"]
            path = a.armdir/"training.json"
            if path.exists() and json.loads(path.read_text())["epoch"] >= through:
                continue
            stage("train",arm=spec["id"],through=through)
            a.through=through
            f.train_stage(a,env,monitor,common,assets,spec)
            gc.collect()
            record("training",last_arm=spec["id"],last_pass=through)
        f.summarize(a,plan)
    assert all(json.loads((a.folder/arm/"training.json").read_text())["epoch"]==8
               for arm in cfg["arms"])

    predout = a.folder/"hold_multiseed"
    predout.mkdir(exist_ok=True)
    before = {arm:f.sha(a.folder/arm/"latest.pt") for arm in cfg["arms"]}
    rows = []
    for spec in plan["arms"]:
        arm = spec["id"]
        stage("seal_prediction",arm=arm)
        a.armdir=a.folder/arm
        with torch.no_grad():
            model,_,saved=f.load_arm(a,env,monitor,common,assets,spec)
            assert saved["epoch"] == 8 and saved["seed"] == a.seed
            state_before=f.j.state_hash(model.state_dict().items())
            tune=predict_split(model,env,"tune")
            with np.load(a.armdir/"epoch8.npz") as prior:
                tune_np=tune.cpu().numpy()
                replay_error=float(np.max(np.abs(tune_np-prior["tune_prediction"])))
                np.testing.assert_allclose(tune_np,prior["tune_prediction"],rtol=0,atol=1e-6)
            hold=predict_split(model,env,"hold").cpu().numpy()
            assert hold.shape == (272,5000)
            assert f.j.state_hash(model.state_dict().items()) == state_before
            path=predout/(arm+"_predictions.npz")
            np.savez_compressed(path,prediction=hold,perts=np.asarray(env[2]["perts"]["hold"]).astype(str))
            history=json.loads((a.armdir/"training.json").read_text())
            assert history["checkpoint_sha256"] == before[arm]
            rows.append(dict(arm=arm,name=spec["name"],seed=a.seed,epoch=8,
                checkpoint_sha256=before[arm],prediction_file=path.name,
                prediction_sha256=f.sha(path),max_tune_prediction_replay_error=replay_error,
                tune_PD=history["history"][-1]["scores"]["tune_PD"]))
        del model,saved,tune,tune_np,hold
        gc.collect()
    assert before == {arm:f.sha(a.folder/arm/"latest.pt") for arm in cfg["arms"]}
    f.fresh.write(predout/"prediction_seal.json",dict(status="complete",seed=a.seed,rows=rows,
        config_sha256=config_hash,scientific_code_sha256=f.code_hash(),
        checkpoint_files_unchanged=True,model_states_unchanged=True,HOLD_outcome_access=False,
        tune_perts=np.asarray(env[2]["perts"]["tune"]).astype(str).tolist(),
        sealed_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
    record("pass8_predictions_sealed",replays=len(rows),
           max_tune_prediction_replay_error=max(r["max_tune_prediction_replay_error"] for r in rows))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--through",type=int,default=8)
    p.add_argument("--deadline",type=float,required=True)
    p.add_argument("--arms",default="")
    p.add_argument("--worker",action="store_true")
    a=p.parse_args()
    if a.worker:
        worker(a)
    else:
        a.worker_script=__file__
        raise SystemExit(supervise(a))


if __name__ == "__main__":
    main()
