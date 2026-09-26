"""Aggregate completed Actions outputs; never execute an experiment locally."""
import json,re
from pathlib import Path
ROOT=Path("reports/direct_mil_gap")
CURRENT=.574751385138619
HISTORICAL=.6025499488874759
folders=("frozen","learning","extra","readout","control","requested","teacher","interactions","restoration","post_readout","final_seed_panel")
rows=[];runs=[]
for folder in folders:
    for path in sorted((ROOT/folder).rglob("results.json")):
        if "baseline" in path.parts:continue
        cloudpath=path.parent/"cloud_results.ref.json"
        cloud=json.loads(cloudpath.read_text()) if cloudpath.exists() else None
        record=json.loads(path.read_text())
        if not isinstance(record,list):continue
        match=re.search(r"(36\d{9})",str(path));run=match.group(1) if match else None
        runs.append({"panel":folder,"run_id":run,"cloud":cloud})
        for original in record:
            r=dict(original);r["panel"]=folder;r["result_path"]=str(path)
            r["evaluation_run_id"]=run;r["viper_results"]=cloud
            if "step03_hold_PD" not in r:continue
            rows.append(r)
# Every completed curve checkpoint is included, selected or not.
(ROOT/"ALL_ARMS.json").write_text(json.dumps(rows,indent=2)+"\n")
lines=[
"# Direct-MIL gap decomposition — measured results",
"",
"Status: investigation in progress. All model execution uses GitHub Actions on mantra-rico-l4-regular-2. Selection is TUNE-only.",
"",
"Frozen CURRENT is 0.574751385138619 at seed 123460, aligned_legacy epoch 16. The immutable source commit is 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a9c8eb4f2a9c8eb4f2a9c8eb4f2a9c8eb4f2a.",
"",
"Baseline replay run 36266353390 recovered all three checkpoints with maximum absolute array error 0.0. Canonical checkpoint SHA256: 3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1. Epoch selection remains the original TUNE selection.",
"",
"## Two necessary corrections to the proposed decomposition",
"",
"1. The archived final predictions reproduce 0.6025499488874759 on historical HOLD truth but 0.596684811734316 on current HOLD truth. The perturbation and gene axes are verified, including explicit Ensembl-to-symbol matching against immutable atlas var metadata. The response matrices differ. At fixed historical predictions, the scoring-surface change contributes 0.0058651371531599 (21.1% of the nominal gap); this is an evaluation difference, not a model gain. CURRENT scores 0.5786988771610662 on historical truth.",
"2. The exact selected student descriptor archive (SHA256 1240821cbc704a898127c7fc305719c68a898cadf7bc006fd50a9cafb32793e5) is 144+32, despite its family64_raw_interaction name. The 144-D block uses alphagenome97_raw, esmc_prior770_raw, rna_biology, joung_ppr_src, interaction. Its builder records a 32-D raw-interaction append. The seven-block 64+112 recipe is a distinct builder contract; it must not be presented as those selected bytes.",
"",
"Historical lineage includes FIT+TUNE completion and an archived gene-shift FIT+TUNE refit. Archived interventions are diagnostics until their entire upstream contract is certified. New FIT-only refits do not retroactively certify their archived upstream inputs.",
"",
"## Main A/B table",
"",
"Recovered gap is R=(arm−CURRENT)/(0.6025499488874759−CURRENT). Full-precision CURRENT is used. For single-factor arms this is the recovered fraction relative to CURRENT, not an additive cumulative attribution. Step02=Step03 for the current identity readout. A dagger marks an archival diagnostic. Every duration checkpoint is shown; * identifies the TUNE-selected checkpoint.",
"",
"| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Δ HOLD vs CURRENT | Cumulative recovered gap |",
"|---|---|---|---:|---:|---:|---:|---:|"
]
lines[4]="Frozen CURRENT is 0.574751385138619 at seed 123460, aligned_legacy epoch 16. The immutable source commit is 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a."
for r in rows:
    name=r["arm"]
    if "epoch" in r:name+="@"+str(r["epoch"])
    if r.get("historical_diagnostic"):name+=" †"
    if r.get("selected"):name+=" *"
    changed=", ".join(r.get("changed_components",[])) or "none"
    trained=r.get("retrained",r.get("retrained_student",False))
    if r.get("readout_FIT_fitted"):training="Readout only"
    else:training="Yes" if trained else "No"
    pd=r["step03_hold_PD"]
    lines.append(f"| {name} | {changed} | {training} | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {pd:.9f} | {pd-CURRENT:+.9f} | {100*(pd-CURRENT)/(HISTORICAL-CURRENT):.2f}% |")
lines.extend(["","## Current conclusions and limits","",
"At matched current settings, historical temperature, family weight, full scorer, and inference memory transforms all reduce TUNE and HOLD. All-donor support is already identical (1427 FIT donors), so that arm is a no-op.",
"",
"The 8/16/32/48/64/80/96 checkpoint curve selects epoch 16 on TUNE. Epoch 96 scores 0.572996823 HOLD. Exact recovered historical initialization gives the same result as the clean current constructor; it explains zero in this matched test.",
"",
"The exact archived student descriptor alone gives 0.583248684 HOLD (+0.008497298; 30.6% nominal recovery). Its archived FIT-only completion counterpart gives 0.580328230 (+0.005576845; 20.1%), pending full upstream certification. Historical teacher keys alone give 0.554538358. These effects must not be added without interactions.",
"",
"The mandatory readout 2×2 holds the current shift fixed and fits the historical 246-feature calibration method on common current FIT global-control truth. For current coefficients its historical route is obtained by fixed decoder projection into the archived coefficient basis. It is an explicitly adapted historical diagnostic, not an assertion of native historical prediction parity. Native archival output parity is checked separately.",
"",
"Historical calibration adds 0.004283813 on current Step02 and 0.012901138 on archived Step02. The difference-in-differences is +0.008617325. The legal current coefficient/control calibration counterpart loses both TUNE and HOLD.",
"",
"## Provenance and diagnostics","",
"[ALL_ARMS.json](ALL_ARMS.json) retains per-arm source commit, training/evaluation run, checkpoint and prediction hashes, TUNE selection, split-legality fields, coefficient correlations, alignment, both learned-query and fixed-family collapse statistics, query-only HOLD, and retrieval entropy/concentration/logit contributions. Source reports and receipts below retain complete arrays' cloud references. Missing diagnostics are labeled, never inferred.",
"",
"The baseline stable rank 20.415960 and mean pair cosine 0.017576 are for fixed Family64 identity_z. The learned 128-D student query has stable rank 6.941823 and mean pair cosine 0.167390. Canonical query-only HOLD is 0.535505839; 0.534435317 is the three-seed mean.",
"",
"| Panel | Actions run | ViperCloud revision | Verified cloud files |",
"|---|---|---|---|"])
for r in runs:
    c=r["cloud"] or {};rev=c.get("snapshot",{}).get("revision","pending")
    run=r["run_id"];link=f"[{run}](https://github.com/pvd232/rico-rebuild/actions/runs/{run})" if run else "unknown"
    lines.append(f"| {r['panel']} | {link} | {rev} | {c.get('files','pending')} |")
(ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
print("Recorded",len(rows),"completed arms/checkpoints")

