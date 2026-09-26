"""Recover exact student descriptor from ordered, ranged, concatenated archive parts."""
import io, json, hashlib, os, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zstandard
from rico.experiments import direct_mil_gap as gap
REV="a3c7405f375ba2f18f856fbfebe6480e98792df0"
PREFIX="mantra_reinstantiation/mantra_reinstantiation_47928928e9de_20260728T164905Z"
TARGETS={"historical_initial.pt":"18e400e4f3d826608632daca9f0331ca9d07337c9a0dd06e1f38f04e63ab658e","historical_student.npz":"1240821cbc704a898127c7fc305719c68a898cadf7bc006fd50a9cafb32793e5",
         "historical_student_build.json":"1745fff6a2f9d19d5cfee752fd3fe39ca5f747e1ad4a5218c0bc098eb9d6a5c1"}
CHUNK=8*1024*1024
WORKERS=12

class Parts(io.RawIOBase):
    def __init__(self,out):
        self.part=0;self.total=0;self.last=time.monotonic();self.out=out
        self.pool=ThreadPoolExecutor(max_workers=WORKERS)
        self.queue=[];self.block=b"";self.pos=0;self.cursor=0;self.length=0
    def readable(self):return True
    def open_part(self):
        self.part+=1
        if self.part>25:return False
        self.url=f"https://huggingface.co/datasets/pvd232/k562-gwps-raw-v18/resolve/{REV}/{PREFIX}/archives/sota_reproducer/parts/part-{self.part:06d}.tar.zst.part"
        with urllib.request.urlopen(urllib.request.Request(self.url,method="HEAD"),timeout=90) as r:
            self.url=r.geturl();self.length=int(r.headers["Content-Length"])
        self.cursor=0
        print("ARCHIVE_PART",self.part,"bytes",self.length,flush=True)
        self.refill()
        return True
    def fetch(self,start,end,url,part):
        cache=gap.ROOT/"archive_cache"/f"part-{part:06d}"/f"{start:012d}.bin"
        if cache.exists() and cache.stat().st_size==end-start+1:return cache.read_bytes()
        for attempt in range(3):
            try:
                req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"})
                with urllib.request.urlopen(req,timeout=120) as r:
                    cr=r.headers.get("Content-Range","")
                    if r.status!=206 or not cr.startswith(f"bytes {start}-{end}/"):
                        raise RuntimeError(f"Range server mismatch: status={r.status}, range={cr}, expected={start}-{end}")
                    value=r.read()
                if len(value)!=end-start+1:raise RuntimeError("Short ranged response")
                # Cache the first eight GiB, making early-object retries cheap.
                if part<=2:
                    cache.parent.mkdir(parents=True,exist_ok=True);cache.write_bytes(value)
                return value
            except Exception:
                if attempt==2:raise
    def refill(self):
        while len(self.queue)<WORKERS and self.cursor<self.length:
            end=min(self.cursor+CHUNK,self.length)-1
            self.queue.append(self.pool.submit(self.fetch,self.cursor,end,self.url,self.part))
            self.cursor=end+1
    def readinto(self,buffer):
        if self.pos==len(self.block):
            if not self.queue and not self.open_part():return 0
            self.block=self.queue.pop(0).result();self.pos=0;self.refill()
        n=min(len(buffer),len(self.block)-self.pos)
        buffer[:n]=self.block[self.pos:self.pos+n];self.pos+=n;self.total+=n
        if time.monotonic()-self.last>20:
            progress={"part":self.part,"compressed_bytes":self.total}
            (self.out/"stream_progress.json").write_text(json.dumps(progress))
            print("ARCHIVE_PROGRESS",json.dumps(progress),flush=True);self.last=time.monotonic()
        return n
    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
        super().close()

def main():
    if not os.environ.get("GITHUB_ACTIONS"):raise RuntimeError("Actions only")
    root=gap.ROOT/"historical_inputs";root.mkdir(parents=True,exist_ok=True)
    out=Path(os.environ["OUT"]);out.mkdir(parents=True,exist_ok=True)
    missing={v:k for k,v in TARGETS.items() if not (root/k).exists() or gap.base.sha(root/k)!=v}
    if missing:
        with Parts(out) as parts:
            with zstandard.ZstdDecompressor().stream_reader(parts) as reader:
                with tarfile.open(fileobj=reader,mode="r|") as archive:
                    count=0
                    for member in archive:
                        count+=1
                        if count%1000==0:print("ARCHIVE_MEMBER",count,member.name,flush=True)
                        digest=Path(member.name).name
                        if digest not in missing:continue
                        value=archive.extractfile(member).read()
                        if hashlib.sha256(value).hexdigest()!=digest:raise RuntimeError("Object hash mismatch")
                        name=missing.pop(digest);(root/name).write_bytes(value)
                        print("EXACT_HISTORICAL_OBJECT",name,digest,len(value),flush=True)
                        if not missing:break
    if missing:raise RuntimeError("Requested objects absent")
    gap.base.write_json(out/"archive_extraction.json",{"revision":REV,"objects":TARGETS,"root":str(root),"source_commit":os.environ["GITHUB_SHA"]})
    print("HISTORICAL_STUDENT_BUILD",(root/"historical_student_build.json").read_text(),flush=True)
if __name__=="__main__":main()
