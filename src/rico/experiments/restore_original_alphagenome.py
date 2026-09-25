"""Restore one exact scientific object from its immutable HF archive stream.
Only the requested member is written; no arbitrary tar path is extracted.
Memory is bounded and archive parts are streamed, not retained on local disk.
"""
import io,json,hashlib,tarfile,time,argparse
from pathlib import Path
import requests,zstandard
from huggingface_hub import hf_hub_url
ROOT=Path(__file__).resolve().parent
CONTROL_REVISION='a3c7405f375ba2f18f856fbfebe6480e98792df0'
SHA='e264975ae3d6ba58f276788a4b85d08019ef3894d16334ad9a7501c42cb297e3'
MEMBER='objects/sha256/e2/'+SHA
TARGET=ROOT/'ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

class Parts(io.RawIOBase):
 def __init__(self,parts):
  self.parts=parts;self.i=-1;self.stream=None;self.response=None;self.position=0;self.total=0
  self.digest=None;self.completed=[];self.started=time.monotonic();self.last_log=0
 def readable(self):return True
 def next_part(self):
  if self.stream is not None:
   p=self.parts[self.i]
   if self.position!=p['size_bytes'] or self.digest.hexdigest()!=p['sha256']:raise ValueError('archive part checksum mismatch')
   self.completed.append(p);self.response.close()
  self.i+=1
  if self.i==len(self.parts):return False
  p=self.parts[self.i];url=hf_hub_url(p['huggingface_repo_id'],p['huggingface_path'],repo_type=p['huggingface_repo_type'],revision=p['data_revision'])
  self.response=requests.get(url,stream=True,timeout=(30,120));self.response.raise_for_status()
  self.stream=self.response.raw;self.position=0;self.digest=hashlib.sha256()
  print('READ_PART',self.i+1,p['data_revision'],flush=True);return True
 def readinto(self,b):
  while True:
   if self.stream is None and not self.next_part():return 0
   raw=self.stream.read(len(b))
   if raw:
    self.position+=len(raw);self.total+=len(raw);self.digest.update(raw);b[:len(raw)]=raw
    if self.total-self.last_log>=256*1024*1024:
     self.last_log=self.total;print('RESTORE_PROGRESS',json.dumps({'compressed_bytes':self.total,'MB_per_second':self.total/1e6/(time.monotonic()-self.started)}),flush=True)
    return len(raw)
   if not self.next_part():return 0

def main():
 global ROOT,TARGET
 ap=argparse.ArgumentParser();ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 ROOT=args.output;ROOT.mkdir(parents=True,exist_ok=True);TARGET=ROOT/'ALPHAGENOME_CIS_LOCAL_CACHE_V408_PERTS_FULL2057.npz'
 lock=json.loads(args.lock.read_text())
 if TARGET.exists():
  if sha(TARGET)!=SHA:raise ValueError('existing output has wrong checksum')
  print('ALPHAGENOME_ALREADY_VERIFIED',TARGET,flush=True);return
 a=lock['original_gene_cache_archive']
 source=Parts(sorted(a['parts'],key=lambda x:x['part_number']))
 found=False
 with io.BufferedReader(source,buffer_size=2**20) as stream,zstandard.ZstdDecompressor().stream_reader(stream) as dec:
  with tarfile.open(fileobj=dec,mode='r|') as tar:
   for member in tar:
    if member.name!=MEMBER:continue
    if not member.isfile() or member.size!=406495324:raise ValueError('wrong object size or type')
    h=hashlib.sha256();tmp=TARGET.with_suffix('.npz.partial')
    with tar.extractfile(member) as f,tmp.open('wb') as dest:
     for buf in iter(lambda:f.read(1<<20),b''):h.update(buf);dest.write(buf)
    if h.hexdigest()!=SHA:raise ValueError('restored AlphaGenome object checksum mismatch')
    tmp.replace(TARGET);found=True;break
 if not found:raise ValueError('pinned object absent from archived stream')
 receipt={'status':'verified','path':str(TARGET),'sha256':SHA,'bytes':TARGET.stat().st_size,
          'repo':'pvd232/k562-gwps-raw-v18','control_revision':CONTROL_REVISION,
          'archive_id':a['archive_id'],'tar_member':MEMBER,'archive_index_sha256':lock['archive_index_sha256'],
          'complete_parts_verified':len(source.completed),'compressed_bytes_streamed':source.total,
          'object_checksum_verified':True,'whole_archive_checksum_verified':False}
 (ROOT/'alphagenome_restoration_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print('ALPHAGENOME_RESTORED',json.dumps(receipt),flush=True)
if __name__=='__main__':main()
