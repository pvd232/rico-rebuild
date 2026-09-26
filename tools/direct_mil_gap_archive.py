"""Stream concatenated pinned archive parts; persist only exact requested objects."""
import io, json, hashlib, os, tarfile, time, urllib.request
from pathlib import Path
import zstandard
from rico.experiments import direct_mil_gap as gap
REV="a3c7405f375ba2f18f856fbfebe6480e98792df0"
PREFIX="mantra_reinstantiation/mantra_reinstantiation_47928928e9de_20260728T164905Z"
TARGETS={"historical_student.npz":"1240821cbc704a898127c7fc305719c68a898cadf7bc006fd50a9cafb32793e5",
         "historical_student_build.json":"1745fff6a2f9d19d5cfee752fd3fe39ca5f747e1ad4a5218c0bc098eb9d6a5c1"}

class Parts(io.RawIOBase):
    def __init__(self):
        self.part=0; self.response=None; self.total=0; self.last=time.monotonic()
    def readable(self): return True
    def readinto(self, buffer):
        while True:
            if self.response is None:
                self.part+=1
                if self.part>25: return 0
                url=f"https://huggingface.co/datasets/pvd232/k562-gwps-raw-v18/resolve/{REV}/{PREFIX}/archives/sota_reproducer/parts/part-{self.part:06d}.tar.zst.part"
                self.response=urllib.request.urlopen(url,timeout=90)
                print("ARCHIVE_PART",self.part,flush=True)
            block=self.response.read(len(buffer))
            if not block:
                self.response.close(); self.response=None; continue
            buffer[:len(block)]=block; self.total+=len(block)
            if time.monotonic()-self.last>25:
                print("ARCHIVE_STREAM_BYTES",self.total,flush=True); self.last=time.monotonic()
            return len(block)
    def close(self):
        if self.response is not None: self.response.close()
        super().close()

def main():
    if not os.environ.get("GITHUB_ACTIONS"): raise RuntimeError("Actions only")
    root=gap.ROOT/"historical_inputs"; root.mkdir(parents=True,exist_ok=True)
    missing={v:k for k,v in TARGETS.items() if not (root/k).exists() or gap.base.sha(root/k)!=v}
    found=[]
    if missing:
        with Parts() as parts:
            with zstandard.ZstdDecompressor().stream_reader(parts) as reader:
                with tarfile.open(fileobj=reader,mode="r|") as archive:
                    for member in archive:
                        digest=Path(member.name).name
                        if digest not in missing: continue
                        value=archive.extractfile(member).read()
                        if hashlib.sha256(value).hexdigest()!=digest: raise RuntimeError("Archive object digest mismatch")
                        name=missing.pop(digest); (root/name).write_bytes(value)
                        print("EXACT_HISTORICAL_OBJECT",name,digest,len(value),flush=True)
                        found.append(name)
                        if not missing: break
    if missing: raise RuntimeError("Requested objects absent: "+str(missing))
    out=Path(os.environ["OUT"]);out.mkdir(parents=True,exist_ok=True)
    gap.base.write_json(out/"archive_extraction.json",{"revision":REV,"objects":TARGETS,"root":str(root),"source_commit":os.environ["GITHUB_SHA"]})
    print("HISTORICAL_STUDENT_BUILD",(root/"historical_student_build.json").read_text(),flush=True)

if __name__=="__main__":main()
