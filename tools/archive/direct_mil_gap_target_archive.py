"""Recover historical training targets, separately from inference donor values."""
import io,os,tarfile,urllib.request,json
from pathlib import Path
import numpy as np
import zstandard
import direct_mil_gap_archive as archive
from rico.experiments.archive import direct_mil_gap as gap
NAME="historical_training_targets.npz"
EXPECTED="387b195778ce7c5a5b33024b3a841fdb9a294bc44ff35ab19d32d8b07da1e5fd"
REL="mantra_archives/selective_v1930_v1938_6ce904d0b_20260712T205014Z/selective_v1930_v1938_6ce904d0b_20260712T205014Z_chunk_001.tar.zst"
MEMBER="experiments/v1931_sota_freeze/runs/legal386_responseblock_blend_step01_20260704T000000Z/inputs/coefficient_targets/fit_tune_ctrl19_matched_response_coefficients.npz"
class Single(archive.Parts):
    def open_part(self):
        self.part+=1
        if self.part>1:return False
        self.url=f"https://huggingface.co/datasets/pvd232/k562-gwps-raw-v18/resolve/{archive.REV}/{REL}"
        with urllib.request.urlopen(urllib.request.Request(self.url,method="HEAD"),timeout=90) as r:
            self.url=r.geturl();self.length=int(r.headers["Content-Length"])
        self.cursor=0;self.refill()
        print("TARGET_ARCHIVE_BYTES",self.length,flush=True)
        return True
def main():
    if not os.environ.get("GITHUB_ACTIONS"):raise RuntimeError("Actions only")
    out=Path(os.environ["OUT"]);out.mkdir(parents=True,exist_ok=True)
    path=gap.ROOT/"historical_inputs"/NAME
    archive.ARCHIVE="historical_training_targets"
    if not path.exists():
        with Single(out) as parts,zstandard.ZstdDecompressor().stream_reader(parts) as reader:
            with tarfile.open(fileobj=reader,mode="r|") as tar:
                for member in tar:
                    if member.name.lstrip("./")==MEMBER:
                        path.write_bytes(tar.extractfile(member).read());break
    if gap.base.sha(path)!=EXPECTED:raise RuntimeError("Historical training target hash mismatch")
    with np.load(path,allow_pickle=True) as z:
        heads={k:{"shape":list(z[k].shape),"dtype":str(z[k].dtype)} for k in z.files if "hold" not in k.lower()}
        contract=str(z["coefficient_contract"]) if "coefficient_contract" in z else None
    gap.base.write_json(out/"training_target_receipt.json",{"revision":archive.REV,"archive":REL,"member":MEMBER,
        "file":str(path),"sha256":EXPECTED,"headers":heads,"contract":contract,"HOLD_loaded":False})
    print("TARGET_RECOVERED",json.dumps(heads),contract,flush=True)
if __name__=="__main__":main()

