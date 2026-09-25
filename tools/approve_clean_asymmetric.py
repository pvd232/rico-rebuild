"""Read-only replay and approval of the already repaired model; no training."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from rico.domain.asymmetric_hopfield import file_sha, load_clean_asymmetric
from rico.domain.hopfield.model import configure_reproducible_torch

EXP = Path("/home/machina/rico-controlstate-stopping-experiment")
CAPSULE = EXP / "frozen_asymmetric_clean/36140377724"
MIL = EXP / "direct_mil_1500_clean_recovery"
SOURCES = {
    "family64": ("family64.npz", "121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30"),
    "ctrl19": ("ctrl19_holdout.npz", "08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f"),
    "response_bundle": ("response_target_bundle.npz", "ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c"),
    "control_state": ("control_state.npz", "abb27ebd81bc8655b9f6b1255f96997295506dfa60218aceec375073ed6844c3"),
    "ppi": ("ppi_prior.npz", "abc154a3df4e9b66d7a97f4b8ad3504f35563f4e7b0914ed33dca216418c5c6f"),
    "grn": ("grn_prior.npz", "6fc3527edf5d81f2d054a8d72c6be886e3c4244a207c4dcc8158a29eecae7421"),
}

def read(p):
    return json.loads(p.read_text())

def write(p, value):
    p.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")

def hashes(root):
    return {str(p.relative_to(root)): file_sha(p) for p in sorted(root.rglob("*")) if p.is_file() and p.suffix != ".log"}

def rowcorr(p, y):
    a=p.astype(np.float64); b=y.astype(np.float64)
    a-=a.mean(1,keepdims=True); b-=b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)

def verify(out):
    out.mkdir(parents=True, exist_ok=False)
    before=hashes(CAPSULE)
    frozen=read(CAPSULE/"frozen.json"); summary=read(CAPSULE/"summary.json")
    restoration=read(CAPSULE/"response_key_restoration.json")
    lock=read(Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    assert restoration["historical_key_source"] == "control_coefficients_fit"
    assert restoration["training_target_unchanged"] == "coefficient_targets_fit"
    assert frozen["run_id"] == "36140377724" and frozen["canonical_seed"] == 123457
    for name,(filename,digest) in SOURCES.items():
        assert file_sha(CAPSULE/"shared_mil"/filename)==digest, name
        if name in ("ppi","grn"):
            assert frozen["upstream_alignment"]["clean_priors"][name+"_sha256"]==digest
        else:
            assert lock["stack"][name+"_sha256"]==digest, "current MIL mismatch: "+name
            assert file_sha(Path(frozen["upstream_alignment"]["sources"][name]["path"]))==digest
    source_contract=read(CAPSULE/"shared_mil/family64_source_contract.json")
    assert source_contract["grn_arm"]=="ppi_joung" and source_contract["grn_source_run"]==36109862564
    shift=read(CAPSULE/"shift_contract.json")
    assert shift["MIL_shift_helper_exact"] is True
    assert file_sha(Path(shift["scoring_path"]))==shift["scoring_sha256"]
    rejected=[]
    for previous in (EXP/"frozen_asymmetric_winner/36147245854", EXP/"frozen_asymmetric_clean/36138438188"):
        try:
            load_clean_asymmetric(previous)
        except ValueError:
            rejected.append(str(previous))
        else:
            raise AssertionError("Prohibited capsule was admitted")
    rows=[]
    with np.load(CAPSULE/"queries.npz",allow_pickle=False) as q, np.load(shift["scoring_path"],allow_pickle=False) as truth:
        for seed in (123457,123458,123459):
            configure_reproducible_torch(seed,torch.device("cuda"),fast_cuda=True)
            m=load_clean_asymmetric(CAPSULE,seed,"cuda")
            with np.load(CAPSULE/f"predictions_{seed}.npz") as old, np.load(CAPSULE/f"scores_{seed}.npz") as scores:
                row={"seed":seed,"policy":m.policy}
                for split in ("tune","hold"):
                    pred=m.predict(q["family_"+split],q["control_"+split])
                    np.testing.assert_array_equal(pred,old[split])
                    values=rowcorr(pred,truth["global_delta_"+split])
                    np.testing.assert_allclose(values,scores[split],atol=1e-12,rtol=0)
                    row[split+"_pd"]=float(values.mean())
                rows.append(row)
    assert hashes(CAPSULE)==before, "Original clean capsule mutated"
    assert abs(rows[0]["hold_pd"]-summary["canonical_hold_pd"])<1e-12
    result={"status":"APPROVED_CLEAN_FROZEN","approved_source_run":36140377724,
        "approval_run":os.environ["GITHUB_RUN_ID"],"approval_commit":os.environ["GITHUB_SHA"],
        "required_source_hashes":{k:v[1] for k,v in SOURCES.items()},
        "source_cloud":read(CAPSULE/"cloud_snapshot.ref.json"),
        "capsule_manifest_sha256":file_sha(CAPSULE/"frozen.json"),
        "all_six_predictions_bitwise_exact":True,"independent_numpy_scoring":True,
        "current_MIL_inputs_exact":True,"repaired_grn_in_family64":True,
        "correct_Hopfield_response_key":True,"legacy_and_wrong_key_capsules_rejected":rejected,
        "canonical_seed":123457,"models":rows,"canonical_hold_pd":rows[0]["hold_pd"],
        "mean_hold_pd":float(np.mean([r["hold_pd"] for r in rows])),
        "encoder_updates":0,"new_selection":False,"source_capsule_unchanged":True,"MIL_unchanged":True,
        "decision":"The clean-prior requirement is mandatory; legacy defects are not accepted for a higher old score.",
        "qualification":"Developmental HOLD; no performance-preservation claim."}
    write(out/"approval.json",result)
    write(out/"source_capsule_hashes.json",before)
    write(out/"code_receipt.json",{"script":file_sha(Path(__file__)),
        "runtime":file_sha(Path("src/rico/domain/asymmetric_hopfield.py"))})
    print("APPROVED_CLEAN",json.dumps(result,sort_keys=True),flush=True)

def publish(out):
    from viper._cloud import ViperCloudDestination, manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    approval=read(out/"approval.json")
    assert approval["status"]=="APPROVED_CLEAN_FROZEN"
    provider=GcsProvider(out,"mantra-mlfg-prod-uscentral1-8e7a")
    prefix="models/asymmetric_clean_approved/"+approval["approval_run"]+"/"
    files=[]; sources={}
    for rel,digest in hashes(out).items():
        p=out/rel; f=SnapshotFileRef(path=prefix+rel,sha256=digest,bytes=p.stat().st_size)
        files.append(f); sources[f.path]=p
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner="pvd232",workspace="rico_rebuild"),
        revision=manifest_revision(tuple(files)),sources=sources,files=tuple(files))
    for f in files: provider.verify_file(provider.file_ref(snapshot,f.path),f)
    receipt={"snapshot":snapshot.model_dump(mode="json"),"model_prefix":prefix,
        "file_count":len(files),"all_cloud_files_verified":True,
        "approval_sha256":file_sha(out/"approval.json"),"source_capsule":approval["source_cloud"]}
    write(out/"cloud_approval.ref.json",receipt)
    print("CLEAN_APPROVAL_PINNED",json.dumps(receipt,sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("verify","publish"));p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();{"verify":verify,"publish":publish}[a.phase](a.output)
