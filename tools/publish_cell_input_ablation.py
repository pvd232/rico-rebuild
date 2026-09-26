"""Verify and persist the completed cell-input ablation and exact code."""
from pathlib import Path
import argparse, hashlib, json, shutil
from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=a.out;result=json.loads((out/"results.json").read_text())
    if [r["arm"] for r in result["rows"]]!=["svd64","coeff210","gene5000"]:
        raise RuntimeError("Incomplete comparison")
    errors={}
    for arm in ("svd64","coeff210","gene5000"):
        replay=json.loads((out/arm/"student_verification.json").read_text())
        errors.update({arm+"/"+k:v for k,v in replay.items()})
        if arm=="svd64":
            errors[arm+"/teacher"]=json.loads((out/arm/"teacher_verification.json").read_text())["max_error"]
        else:
            errors[arm+"/teacher"]=json.loads((out/arm/"teacher.json").read_text())["saved_teacher_replay_max_error"]
    if max(errors.values())>1e-6:raise RuntimeError("Numerical replay failed")
    verification={"verified":True,"max_error":max(errors.values()),"errors":errors,
        "canonical_hold_error":abs(result["rows"][0]["hold_PD"]-.574751385138619),
        "source_commit":json.loads((out/"input_manifest.json").read_text())["source_commit"]}
    (out/"runner_verification.json").write_text(json.dumps(verification,indent=2)+"\n")
    code=out/"code";code.mkdir(exist_ok=True)
    for source in ("src/rico/experiments/direct_mil_cell_input_ablation.py",
        "src/rico/experiments/direct_mil_1500_clean_recovery.py",
        "src/rico/experiments/clean_mil_behavior_distill.py",
        "src/rico/experiments/clean_mil_frozen_teacher.py",
        "src/rico/experiments/clean_mil_ablation.py",
        "src/rico/experiments/direct_mil_unified_encoder_panel.py",
        "src/rico/domain/direct_mil.py",
        "configs/frozen_direct_mil_unified_encoder_candidate_2026-09-25.json",
        "reports/direct_mil_cell_input_ablation_protocol_2026-09-26.md",
        "tools/publish_cell_input_ablation.py"):
        shutil.copyfile(source,code/Path(source).name)
    shutil.copyfile("/home/machina/rico-controlstate-stopping-experiment/targeted_architecture_audit/36146908076-1/teacher.pt",out/"svd64/teacher.pt")
    provider=GcsProvider(out,"mantra-mlfg-prod-uscentral1-8e7a")
    prefix="experiments/direct_mil_cell_input_ablation/"+out.name+"/"
    files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="cloud_results.ref.json")
    items=tuple(SnapshotFileRef(path=prefix+p.relative_to(out).as_posix(),sha256=digest(p),bytes=p.stat().st_size) for p in files)
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner="pvd232",workspace="rico_rebuild"),
        revision=manifest_revision(items),sources={i.path:p for i,p in zip(items,files,strict=True)},files=items)
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    receipt={"snapshot":snapshot.model_dump(mode="json"),"files":len(items),
        "bytes":sum(i.bytes for i in items),"all_cloud_files_verified":True,"prefix":prefix}
    (out/"cloud_results.ref.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)
if __name__=="__main__":main()
