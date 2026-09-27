"""Persist the verified spectral-G prediction blend sprint."""
import argparse,hashlib,json,shutil
from pathlib import Path
from viper._cloud import ViperCloudDestination,manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();out=a.out
    verification=json.loads((out/"runner_verification.json").read_text())
    if not verification["verified"] or verification["max_error"]>1e-6:raise RuntimeError("Replay failed")
    if verification["canonical_hold_error"]>2e-6:raise RuntimeError("Baseline drift")
    rows=json.loads((out/"results.json").read_text())["rows"]
    result=json.loads((out/"results.json").read_text())
    if len(rows)!=22:raise RuntimeError("Calibration panel incomplete")
    if not verification["fresh_process"]:raise RuntimeError("Fresh replay required")
    code=out/"code";code.mkdir(exist_ok=True)
    sources=("src/rico/experiments/direct_mil_spectral_blend.py",
        "tools/publish_spectral_blend.py",
        ".github/workflows/direct-mil-spectral-blend.yml",
        "reports/direct_mil_spectral_blend_protocol_2026-09-27.md",
        "src/rico/experiments/direct_mil_spectral_teacher_combine.py",
        "tools/publish_spectral_teacher_combine.py",
        ".github/workflows/direct-mil-spectral-teacher-combine.yml",
        "reports/direct_mil_spectral_teacher_combine_protocol_2026-09-27.md",
        "src/rico/experiments/direct_mil_teacher_architecture.py",
        "src/rico/experiments/direct_mil_spectral_scorer.py",
        "tools/publish_spectral_scorer.py",
        ".github/workflows/direct-mil-spectral-scorer.yml",
        "reports/direct_mil_spectral_scorer_protocol_2026-09-27.md",
        "src/rico/experiments/direct_mil_spectral_refine.py",
        "tools/publish_spectral_refine.py",
        ".github/workflows/direct-mil-spectral-refine.yml",
        "reports/direct_mil_spectral_refine_protocol_2026-09-27.md",
        "src/rico/experiments/direct_mil_spectral_calibration.py",
        "tools/publish_spectral_calibration.py",
        ".github/workflows/direct-mil-spectral-calibration.yml",
        "reports/direct_mil_spectral_calibration_protocol_2026-09-27.md",
        "configs/frozen_direct_mil_fc_spectral_candidate_2026-09-27.json",
        "src/rico/experiments/direct_mil_fc_shift_confirmation.py",
        "reports/direct_mil_fc_shift_protocol_2026-09-26.md",
        "tools/publish_fc_shift_confirmation.py",
        ".github/workflows/direct-mil-fc-shift-confirmation.yml",
        "src/rico/experiments/direct_mil_merged_graph_replacement.py",
        "reports/direct_mil_merged_graph_protocol_2026-09-26.md",
        "tools/publish_merged_graph_replacement.py",
        ".github/workflows/direct-mil-merged-graph-replacement.yml",
        "src/rico/experiments/direct_mil_fc_graph_cell_ablation.py",
        "reports/direct_mil_fc_graph_cell_protocol_2026-09-26.md",
        "tools/publish_fc_graph_cell_ablation.py",
        "src/rico/domain/control_state.py",
        "src/rico/domain/transport_residuals.py","src/rico/experiments/direct_mil_identity_combinations.py",
        "reports/direct_mil_identity_combinations_protocol_2026-09-26.md",
        "tools/publish_identity_combinations.py","src/rico/experiments/direct_mil_concat_identity_ablation.py",
        "reports/direct_mil_concat_identity_protocol_2026-09-26.md",
        "tools/publish_concat_identity_ablation.py","src/rico/experiments/direct_mil_head_identity_ablation.py",
        "src/rico/experiments/direct_mil_cell_input_ablation.py",
        "src/rico/experiments/direct_mil_1500_clean_recovery.py",
        "src/rico/experiments/clean_mil_behavior_distill.py",
        "src/rico/experiments/clean_mil_frozen_teacher.py",
        "src/rico/experiments/clean_mil_ablation.py",
        "src/rico/experiments/direct_mil_graph_probe.py",
        "src/rico/experiments/direct_mil_unified_encoder_panel.py",
        "src/rico/domain/direct_mil.py",
        "reports/direct_mil_head_identity_protocol_2026-09-26.md",
        "configs/frozen_direct_mil_unified_encoder_candidate_2026-09-25.json",
        "tools/publish_head_identity_ablation.py")
    for name in sources:shutil.copyfile(name,code/Path(name).name)
    (out/"graph_assets").mkdir(exist_ok=True)
    graph=Path("/home/machina/rico-controlstate-stopping-experiment/graph_probe/36151406822-1")
    for name in ("graph_text.pt","manifest.json","tune_freeze.json"):
        shutil.copyfile(graph/name,out/"graph_assets"/("original_"+name))
    prefix="experiments/direct_mil_spectral_blend/"+out.name+"/"
    files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="cloud_results.ref.json")
    items=tuple(SnapshotFileRef(path=prefix+p.relative_to(out).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in files)
    provider=GcsProvider(out,"mantra-mlfg-prod-uscentral1-8e7a")
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner="pvd232",workspace="rico_rebuild"),
        revision=manifest_revision(items),sources={i.path:p for i,p in zip(items,files,strict=True)},files=items)
    for item in items:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    result={"snapshot":snapshot.model_dump(mode="json"),"prefix":prefix,"files":len(items),
        "bytes":sum(i.bytes for i in items),"all_cloud_files_verified":True}
    (out/"cloud_results.ref.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
