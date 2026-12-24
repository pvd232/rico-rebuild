"""Collect compact evidence from exact local catalog archive members and saved reports."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path.cwd()
DEST = ROOT / "paper/evidence/overnight"
SOURCES = DEST / "sources"
MANIFEST: dict = {"schema_version": 1, "sources": {}, "claims": {}}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def retain(name: str, raw: bytes, origin: dict) -> None:
    target = SOURCES / name
    if target.exists() and target.read_bytes() != raw:
        raise ValueError(f"refusing to replace evidence {name}")
    target.write_bytes(raw)
    MANIFEST["sources"][name] = {**origin, "sha256": digest(raw), "bytes": len(raw)}


def object_bytes(sha: str) -> bytes:
    raw = (ROOT / ".viper/store/objects" / sha[:2] / sha).read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"changed catalog artifact {sha}")
    return raw


def member(name: str, run: str, sha: str, path: str, note: str) -> None:
    import io
    with ZipFile(io.BytesIO(object_bytes(sha))) as z:
        raw = z.read(path)
    retain(name, raw, {"kind": "catalog_archive_member", "run_id": run, "archive_sha256": sha, "member": path, "note": note})


def artifact(name: str, run: str, sha: str, output: str, note: str) -> None:
    retain(name, object_bytes(sha), {"kind": "catalog_artifact", "run_id": run, "artifact": output, "note": note})


def local(name: str, path: str, note: str) -> None:
    retain(name, (ROOT / path).read_bytes(), {"kind": "reported_local_evidence", "path": path, "note": note})


def git_file(name: str, ref: str, path: str, note: str) -> None:
    commit = subprocess.check_output(["git", "rev-parse", ref], text=True).strip()
    raw = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    retain(name, raw, {"kind": "git_record", "commit": commit, "path": path, "note": note})


def claim(name: str, source: str, operation: str, **selector) -> None:
    if name in MANIFEST["claims"]:
        raise ValueError(f"duplicate claim {name}")
    MANIFEST["claims"][name] = {"source": source, "operation": operation, **selector}


def j(name, src, *path):
    claim(name, src, "json_value", path=list(path))


def jm(name, src, paths):
    claim(name, src, "json_mean", paths=paths)


def csv_avg(name, src, column, where=None, count=None):
    claim(name, src, "csv_mean", column=column, where=where or {}, expected_count=count)


def json_rows(name, src, path, column_path, where, count):
    claim(name, src, "json_rows_mean", path=path, column_path=column_path, where=where, expected_count=count)


def main():
    SOURCES.mkdir(parents=True, exist_ok=True)
    cpu_run = "01MAH33GSWRKBKAEERHH0FTAFS"
    cpu_sha = "ab17d5456b4470f3dc4815b037a7db3bb1cda37af273ab2fd570d71be476a6b6"
    gpu_run = "01MAH3MDNMAB91CYQXN56G6GCC"
    gpu_sha = "c5e8a8143d069699d706d476e111cd7f08d90ac1eb3eadeac4b842ee66176f06"
    for split, n in (("tune", 82), ("hold", 272)):
        stage1 = f"stage1_{split}.csv"
        transfer = f"transfer_{split}.csv"
        member(stage1,cpu_run,cpu_sha,f"experiments/rico_information/{split}.csv","Frozen three-G-seed readouts and five-epoch teacher pilot; historical targets.")
        member(transfer,cpu_run,cpu_sha,f"docs/publish/paired_{split}.csv","Graph-to-Hopfield paired readout and conditional inference subsets; historical targets.")
        for representation, col in (("annotation","annotations"),("svd256","SVD256"),("family64","Family64"),("graph","graph"),("graph_off","off")):
            for readout in ("linear","knn"):
                csv_avg(f"representation.{representation}.{readout}.{split}.pearson_delta",stage1,f"{col}_{readout}",count=n)
        for arm in ("original_original","original_mean","mean_original","mean_mean"):
            csv_avg(f"mil.teacher_pilot.{arm}.{split}.pearson_delta",stage1,arm,count=n)
        for arm,col in (("ridge","ridge"),("graph","allgraph"),("graph_off","alloff"),("message_only","message"),("graph_seed123465","graph_seed123465"),("off_seed123465","off_seed123465")):
            csv_avg(f"transfer.hopfield.{arm}.{split}.pearson_delta",transfer,col,count=n)
        for size in (426,852,1277,1703):
            for arm,full in (("ridge","ridge"),("graph","graph_seed123465"),("mil","milall")):
                col=f"{arm}_{size}" if arm!="mil" and size!=1703 else (f"mil{size}" if arm=="mil" and size!=1703 else full)
                csv_avg(f"efficiency.conditional_donor.{arm}.n{size}.{split}.pearson_delta",transfer,col,count=n)
        for cap in (1,8,16,32,64):
            csv_avg(f"efficiency.inference_cell_cap.n{cap}.{split}.pearson_delta",transfer,f"mil{cap}",count=n)
        for arm in ("milmean","milshuffle","milall"):
            csv_avg(f"mil.inference_intervention.{arm}.{split}.pearson_delta",transfer,arm,count=n)
    for name,path in (("transfer.md","docs/publish/transfer.md"),("stage1.md","experiments/rico_information/STAGE1.md"),("stage1_receipt.json","experiments/rico_information/receipt.json")):
        member(name,cpu_run,cpu_sha,path,"Original transfer design/results/receipt.")
    member("gpu01_scores.csv",gpu_run,gpu_sha,"scores.csv","Original score table; printed scores rounded to eight decimal places.")
    for name in ("rebuild.py","ot.py","otrebuild.py","locked.json","breadth.sha"):
        member("gpu01_"+name,gpu_run,gpu_sha,name,"Original source/configuration receipt for the corresponding experiment.")
    git_file("gpu01_design.md","a5a4cacc","experiments/rico_information/external/README.md","Full FIT-subset Hopfield refits and initial crossed MIL pilot.")
    for split in ("tune","hold"):
        for size in (426,852,1277,1703):
            arms=[f"{draw}_{size}" for draw in ((1223,) if size==1703 else (1223,1224,1225))]
            csv_avg(f"efficiency.hopfield.refit.n{size}.{split}.pearson_delta","gpu01_scores.csv",split,{"model":["Hopfield"],"arm":arms},3 if size==1703 else 9)
        for train in ("original","mean"):
            for donor in ("original","mean"):
                for output in ("adjusted","raw"):
                    csv_avg(f"mil.crossed_pilot.{train}_{donor}.{output}.{split}.pearson_delta","gpu01_scores.csv",split,{"model":["MIL"],"arm":[train],"donor_keys":[donor],"output":[output]},1)
    artifact("paired_cells.json","01MAH8FGPHV32Z9K0TZ26QBM8X","04ec87949999db61209ce64605a55bcb17a4ed21da8510e6c2e77fa61e015975","paired_cell_scores.summary","Verified scoring stage, 3 matched seeds; P pooled global and W within-GEM OT with separate lane whitening; identical historical scoring targets.")
    artifact("paired_cells_per_gene.npz","01MAH8FGPHV32Z9K0TZ26QBM8X","6b5910db94c5a9d499484460dc8e3f05cc70fbd801afb3910f391be0d609bdf2","paired_cell_scores.scores","Per-seed per-perturbation score arrays, not checkpoint files.")
    for split in ("tune","hold"):
        for arm,raw in (("unrestricted_ot","baseline"),("pooled_global","P_0_1223_"),("within_gem_ot","W_0_1223_")):
            for cells in ("original","repeated_mean"):
                j(f"control.matched.{arm}.{cells}.{split}.pearson_delta","paired_cells.json",split,raw,cells)
        for size in (1,8,16,32,64,0):
            for cells in ("original","repeated_mean"):
                j(f"efficiency.mil.depth.n{size if size else 'all'}.{cells}.{split}.pearson_delta","paired_cells.json",split,f"P_{size}_1223_",cells)
        j(f"efficiency.mil.depth.n16.redraw1224.original.{split}.pearson_delta","paired_cells.json",split,"P_16_1224_","original")
    artifact("transport_effects.json","01MAH908KXTHXWFG0BJ47W7NQZ","570bc3020dd54f30016d378f75b4838107621bf248f0f74e40e0151a3bb3fc0c","transport_effects.effects","Per-gene differences and sensitivity to removing highest-gain perturbations.")
    artifact("budget_report.json","01MAH98S4RX8NRS0W9XY5R66XA","fd4b2c4e0c2893340e02054fdb44d717be6a0931bb1ee4106b79ed9978ab6d3f","score_budget.report","Fixed 27,200-cell balance; diagnostic privileged-teacher + ridge, not production MIL.")
    for split in ("tune","hold"):
        for arm in ("mil","ridge","knn"):
            for budget in ("balanced","capped"):
                for size in (425,850,1700):
                    j(f"efficiency.fixed_budget.{arm}_{budget}.n{size}.{split}.pearson_delta","budget_report.json","scores",split,f"{arm}_{budget}","means",str(size))
    artifact("redraw_report.json","01MAHATBH3YQ0Y90SFPGQRYHEN","131696a9ac4777a61af0e9a958ba32e95ae5dbf667af7dc6d19483cbe23b0a4b","score_redraw.report","32-cell redraws, original/repeated mean/Gaussian marginals.")
    artifact("teacher_production.json","01MAHDEGH124Y3NQYFZ35JAPBP","07d8e8e148e33f8e16b924c03a6ca2ceb57cc5bf8faaf0f04cd0469d847f250e","production_teacher_score.report","3 matched production teacher variants.")
    for split in ("tune","hold"):
        for arm in ("attention","mean","moments"):
            j(f"mil.production_teacher.{arm}.{split}.pearson_delta","teacher_production.json","comparisons",split,"means",arm)
        for arm in ("original","mean","gauss"):
            j(f"mil.redraw32.{arm}.{split}.pearson_delta","redraw_report.json","scores",split,"both","means",arm)
    artifact("hard_gem_scores.json","01MAJEEMCM5QHA5W6YJS64G3VK","355b528885f5c1652201a11f8e56d9726fc0028fd7e4af5e222386f73537774b","same_gem_observed_scores.scores","Same-GEM mean versus unrestricted OT, paired 3 seeds, fixed historical targets.")
    for split in ("tune","hold"):
        for arm in ("same_gem","unrestricted_ot","difference"):
            json_rows(f"control.hard_gem.{arm}.mean.{split}.pearson_delta","hard_gem_scores.json",[],["results",split,arm],{},3)
    local("soft_gem_partial.json","experiments/soft_gem_sweep_20261223/partial_scores.json","Directly rescored nine archived predictions; failed fourth allocation; lambda=.5 missing.")
    for penalty, name in (("0.0","lambda0"),("0.125","lambda0125"),("0.25","lambda025")):
        for split in ("tune","hold"):
            for seed in ("123464","123465","123466"):
                j(f"control.soft_gem.{name}.seed_{seed}.{split}.pearson_delta","soft_gem_partial.json","scores",penalty,seed,split)
            jm(f"control.soft_gem.{name}.mean.{split}.pearson_delta","soft_gem_partial.json",[["scores",penalty,seed,split] for seed in ("123464","123465","123466")])
    local("global_control_20261006.json","experiments/global_control_ablation_20261006/comparison.json","Historical 10,576-control direct comparison, verification=false, distinguish from rebuilt conditions.")
    local("full_control_20261006.json","experiments/full_control_ablation_20261006/comparison.json","Historical 115 additional controls, original and common expanded target comparisons; direct, not verified training.")
    for model,n in (("mil",1),("hopfield",3)):
        for split in ("TUNE","HOLD"):
            for arm,column in (("pooled_global",split),("ot","baseline_"+split)):
                json_rows(f"control.historical_global.{model}.{arm}.{split.lower()}.pearson_delta","global_control_20261006.json",["models"],[column],{"model":[model]},n)
            for arm,column in (("expanded",split),("original","baseline_"+split+"_same_full_control_truth")):
                json_rows(f"control.historical_full.common_target.{model}.{arm}.{split.lower()}.pearson_delta","full_control_20261006.json",["models"],[column],{"model":[model]},n)
            for arm,column in (("expanded",split+"_original_benchmark"),("original","baseline_"+split+"_original_benchmark")):
                json_rows(f"control.historical_full.original_target.{model}.{arm}.{split.lower()}.pearson_delta","full_control_20261006.json",["models"],[column],{"model":[model]},n)
    local("rebuilt_target_scores.json","experiments/rr_prior_comparison_1221/target_scores.json","Fixed predictions scored against historical versus rebuilt target; no retraining.")
    for split in ("tune","hold"):
        for model in ("physical","string"):
            for target in ("rebuilt","historical"):
                json_rows(f"control.target_rebuild.{model}.{target}.{split}.pearson_delta","rebuilt_target_scores.json",["splits",split,"scores"],[target],{"model":[model]},3)
    local("knn_crossfit.json","experiments/knn_crossfit_20261223/results.json","FIT-only K selection for nonlearned features.")
    local("graph_crossfit.json","experiments/knn_crossfit_20261223/graph_results.json","Conditional readout selection on frozen graph representations, not end-to-end cross-fitting.")
    git_file("mil_g_release.json","main","models/direct_mil.json","Frozen Model G production pointer, epoch12, seeds 123467–69; checkpoint replay previously verified.")
    for split in ("TUNE","HOLD"):
        j(f"mil.model_g.mean.{split.lower()}.pearson_delta","mil_g_release.json",f"mean_{split}_PD")
        j(f"mil.model_g.canonical.{split.lower()}.pearson_delta","mil_g_release.json",f"canonical_{split}_PD")
    local("p7_selection.json","experiments/p7_checkin/selection.json","Original P7 archived predicted responses rescored, production pointer separately G.")
    for split in ("tune","hold"):
        for repr_name in ("annotations","svd256","family64"):
            for choice in ("selected","fixed_32"):
                j(f"representation.crossfit.{repr_name}.{choice}.{split}.pearson_delta","knn_crossfit.json","results",repr_name,"eval",split,choice)
        for repr_name in ("graph","off"):
            for choice in ("selected","fixed_32"):
                j(f"representation.crossfit.{repr_name}.{choice}.{split}.pearson_delta","graph_crossfit.json","results",repr_name,"means",split,choice)
        for seed_index,seed in enumerate((123464,123465,123466)):
            for arm,raw in (("unrestricted_ot",f"{split}_original"),("pooled_global",f"{split}_P_0_1223_original"),("within_gem_ot",f"{split}_W_0_1223_original")):
                claim(f"control.matched.{arm}.seed_{seed}.{split}.pearson_delta","paired_cells_per_gene.npz","npz_seed_mean",array=raw,index=seed_index,expected_count=82 if split=="tune" else 272)
            for cap in (1,8,16,32,64,0):
                claim(f"efficiency.mil.depth.n{cap if cap else 'all'}.seed_{seed}.{split}.pearson_delta","paired_cells_per_gene.npz","npz_seed_mean",array=f"{split}_P_{cap}_1223_original",index=seed_index,expected_count=82 if split=="tune" else 272)
    local("hopfield_loss_20261220.json","experiments/hopfield_loss_ablation_20261220/results.json","Earlier Dec 20 3-seed ablation, native historical receipt IDs retained in source; not a current native metric.")
    local("hopfield_sweep_20261220.json","experiments/hopfield_sweep_20261220/results.json","Earlier Dec 20 prior-width/regularization/donor ablation; TUNE policy selection.")
    git_file("hopfield_fresh.json","4ee91938","experiments/hopfield_training_20261007/model-file-map-fresh-20261223.json","Single fresh Hopfield run, direct execution; TUNE-selected epoch30.")
    for split in ("tune","hold"):
        j(f"hopfield.fresh.{split}.pearson_delta","hopfield_fresh.json",split.upper())
        for arm in ("calibrated","kl_only","equal_gradient","mse_only"):
            j(f"hopfield.loss_ablation.{arm}.{split}.pearson_delta","hopfield_loss_20261220.json","summary",arm,f"{split}_mean")
        for arm in ("reference","p1_w64","p1000_w64","p100000_w128","restricted"):
            j(f"hopfield.prior_ablation.{arm}.{split}.pearson_delta","hopfield_sweep_20261220.json","summary",arm,f"{split}_mean")
    (DEST/"manifest.json").write_text(json.dumps(MANIFEST,indent=2,sort_keys=True)+"\n")
    print(len(MANIFEST["sources"]),"sources",len(MANIFEST["claims"]),"claims")


if __name__ == "__main__":
    main()
