"""Restore already materialized, hash-pinned inputs onto the experiment runner."""
import hashlib,json,os,subprocess,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
if not os.environ.get("GITHUB_ACTIONS"):raise RuntimeError("Actions only")
ROOT=Path("/home/machina/rico-controlstate-stopping-experiment/direct_mil_gap")
manifest=json.loads(Path("configs/direct_mil_gap_materialized_inputs.json").read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def one(row):
    p=ROOT/"materialized"/row["name"];p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():subprocess.run(["gcloud","storage","cp","--quiet",row["uri"],str(p)],check=True,capture_output=True)
    if p.stat().st_size!=row["bytes"] or sha(p)!=row["sha256"]:raise RuntimeError("Restored source hash mismatch: "+row["name"])
    return row["name"]
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,manifest["files"]))
root=ROOT/"current_teacher_inputs"/"build_matched_control_residuals"
for filename,group in (("matched_control_residuals.npz","matched_control_residuals"),
                       ("matched_control_residuals.json","matched_control_residuals"),
                       ("matched_control_residual_cells.npy","matched_control_residual_cells")):
    dest=root/group/"responses"/filename;dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():dest.symlink_to(ROOT/"materialized/teacher1500"/filename)
with np.load(ROOT/"materialized/teacher1500/matched_control_residuals.npz",allow_pickle=False) as z:
    splits=sorted(set(z["residual_cell_split_labels"].astype(str)))
    if "hold" in splits or "hold_proxy" in splits:raise RuntimeError("HOLD response cells are present: do not load them")
    print("TEACHER_OBSERVATION_SPLITS",splits,flush=True)
headers={}
for row in manifest["files"]:
    if not row["name"].endswith(".npz") or row["name"].startswith("teacher"):continue
    with zipfile.ZipFile(ROOT/"materialized"/row["name"]) as archive:
        fields={}
        for name in archive.namelist():
            with archive.open(name) as f:
                version=np.lib.format.read_magic(f)
                shape,fortran,dtype=(np.lib.format.read_array_header_1_0(f) if version==(1,0) else np.lib.format.read_array_header_2_0(f))
                fields[name]={"shape":shape,"dtype":str(dtype)}
        headers[row["name"]]=fields
out=Path(os.environ["OUT"]);out.mkdir(parents=True,exist_ok=True)
(out/"materialized_input_headers.json").write_text(json.dumps(headers,indent=2))
(out/"materialized_input_manifest.json").write_text(json.dumps(manifest,indent=2))
print("MATERIALIZED_HEADERS",json.dumps(headers),flush=True)
print("VERIFIED_EXISTING_INPUTS",len(manifest["files"]),flush=True)

