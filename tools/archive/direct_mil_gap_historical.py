"""Verify historical input bytes and inspect array headers without loading response truth."""
import argparse, ast, json, os, tarfile, zipfile
from pathlib import Path
from rico.experiments.archive import direct_mil_gap as gap

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=gap.context(a)
    root=gap.ROOT/"historical_inputs"
    root.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path("configs/direct_mil_gap_historical_inputs.json").read_text())
    allowed={r["role"]:r for r in manifest["files"]}
    with tarfile.open("/home/machina/rico-gap-historical-20260926.tar") as archive:
        for member in archive:
            if member.name not in allowed or not member.isfile():
                raise RuntimeError("Unexpected archive entry")
            target=root/member.name
            if not target.exists():
                target.write_bytes(archive.extractfile(member).read())
            if gap.base.sha(target)!=allowed[member.name]["sha256"]:
                raise RuntimeError("Historical input hash mismatch: "+member.name)
    result={"root":str(root),"verified_input_manifest":manifest,"headers":{}}
    for name in allowed:
        if not name.endswith(".npz"): continue
        with zipfile.ZipFile(root/name) as z:
            result["headers"][name]={}
            for field in z.namelist():
                if not field.endswith(".npy"):continue
                with z.open(field) as f:
                    magic=f.read(8)
                    n=int.from_bytes(f.read(2 if magic[6]==1 else 4),"little")
                    header=ast.literal_eval(f.read(n).decode())
                    result["headers"][name][field]={"shape":header["shape"],"dtype":header["descr"]}
    a.out.mkdir(parents=True,exist_ok=True)
    gap.base.write_json(a.out/"historical_input_inventory.json",result)
    print(json.dumps(result["headers"],sort_keys=True),flush=True)
    gap.base.write_json(a.out/"runner_verification.json",{"verified":True,"files":len(allowed),"github_run_id":os.environ["GITHUB_RUN_ID"]})

if __name__=="__main__":
    main()
