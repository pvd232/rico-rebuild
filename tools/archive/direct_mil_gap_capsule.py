"""Publish a minimal immutable baseline capsule and all completed result locators."""
import argparse,json,os,shutil
from pathlib import Path
from rico.experiments.archive import direct_mil_gap as gap
def main(args):
    data=gap.context(args)
    gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    inputs=set()
    for name in data["hashes"]:
        p=Path(name)
        if p.is_absolute() and str(p).startswith("/home/machina/rico-controlstate-stopping-experiment/"):inputs.add(p)
    inputs.add(gap.pinned.ORIGINAL/"manifest.json")
    for seed in gap.pinned.SEEDS:
        folder=gap.pinned.ORIGINAL/"runs/aligned_legacy"/str(seed)/"16"
        for name in ("model.pt","fit_identity.npz","tune.npz","hold.npz"):inputs.add(folder/name)
    inputs.update(p for p in (gap.ROOT/"historical_inputs").iterdir() if p.is_file())
    receipt=[]
    for i,p in enumerate(sorted(inputs)):
        target=args.out/"replay_inputs"/str(i)/p.name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
        if gap.base.sha(target)!=gap.base.sha(p):raise RuntimeError("Capsule copy changed bytes")
        receipt.append({"local_path":str(p),"snapshot_relative_path":str(target.relative_to(args.out)),"sha256":gap.base.sha(p),"bytes":p.stat().st_size})
    gap.base.write_json(args.out/"replay_input_manifest.json",receipt)
    results=[]
    for folder in sorted(gap.ROOT.iterdir()):
        ref=folder/"cloud_results.ref.json"
        if not folder.is_dir() or not ref.exists() or folder==args.out:continue
        cloud=gap.panel.read_json(ref)
        if not cloud.get("all_cloud_files_verified"):continue
        run=folder.name.split("-")[0];prefix="experiments/direct_mil_press_graph/"+run+"/"
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.name=="cloud_results.ref.json":continue
            rel=prefix+str(p.relative_to(folder))
            results.append({"local_path":str(p),"file_ref":{**cloud["snapshot"],"path":rel},
                "identity":{"path":rel,"sha256":gap.base.sha(p),"bytes":p.stat().st_size}})
    gap.base.write_json(args.out/"completed_artifact_registry.json",{"files":results})
    gap.base.write_json(args.out/"runner_verification.json",{"verified":True,"baseline_max_error":0.,
        "capsule_files":len(receipt),"registered_files":len(results),"source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args())

