"""Restore only hash-pinned experiment artifacts; never train or score."""
import argparse,hashlib,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from viper.gcs import GcsProvider
from viper.references import GcsFileRef,SnapshotFileRef
def main(args):
    registry=json.loads(args.receipt.read_text())
    rows=registry["files"]
    if args.only_run:rows=[r for r in rows if "/"+args.only_run+"/" in r["file_ref"]["path"]]
    def one(r):
        path=Path(r["local_path"])
        if not path.resolve().is_relative_to(Path("/home/machina/rico-controlstate-stopping-experiment")):raise ValueError("Restore path outside experiment root")
        identity=SnapshotFileRef.model_validate(r["identity"])
        if path.exists():
            with path.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
            if path.stat().st_size!=identity.bytes or actual!=identity.sha256:raise ValueError("Existing bytes differ: "+str(path))
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            ref=GcsFileRef.model_validate(r["file_ref"])
            GcsProvider(path.parent,ref.bucket,prefix=ref.prefix).fetch_to_path(ref,identity,path)
        return str(path)
    with ThreadPoolExecutor(max_workers=6) as pool:done=list(pool.map(one,rows))
    print("Verified or restored",len(done),"files")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receipt",type=Path,required=True);p.add_argument("--only-run");main(p.parse_args())

