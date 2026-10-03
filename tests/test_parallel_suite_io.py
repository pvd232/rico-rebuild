from pathlib import Path
import hashlib,json,sys
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).parents[1]/'tools'))
from parallel_suite_io import IncrementalPublication,Exchange,import_arm,REL,SOURCE
class Ref:
 def __init__(self,p):self.sha256=hashlib.sha256(p.read_bytes()).hexdigest()
 def model_dump(self,**kw):return dict(sha256=self.sha256)
class Cloud:
 def __init__(self):self.uploads=[];self.verified=[];self.fail=False
 def resolved_files(self,destination,files):self.uploads.append(set(files));return {k:Ref(p) for k,p in files.items()}
 def verify_file(self,ref):
  if self.fail:raise RuntimeError('Cloud unavailable')
  self.verified.append(ref.sha256)
class Suite(IncrementalPublication):
 def __init__(self,root):self.root=root;self.report=root/REL;self.report.mkdir(parents=True);self.cloud=Cloud();self.destination=None

def test_unchanged_reports_are_not_reuploaded(tmp_path):
 s=Suite(tmp_path);p=s.report/'a.json';p.write_text('{}');s.publish();s.publish()
 assert len(s.cloud.uploads)==1 and len(s.cloud.verified)==1
 p.write_text('{"changed":true}');s.publish();assert len(s.cloud.uploads)==2

def test_changed_only_and_failed_verification_does_not_advance_index(tmp_path):
 s=Suite(tmp_path);(s.report/'a.json').write_text('{}');s.publish();before=(s.report/'incremental_cloud_receipts.json').read_bytes()
 (s.report/'b.json').write_text('{}');s.cloud.fail=True
 with pytest.raises(RuntimeError):s.publish()
 assert (s.report/'incremental_cloud_receipts.json').read_bytes()==before
 assert s.cloud.uploads[-1]=={str((s.report/'b.json').relative_to(tmp_path))}
class Queue(Exchange):
 def __init__(self):self.values={}
 def get(self,key):return self.values.get(key)
 def put(self,key,value,create=False):
  if create:assert key not in self.values
  self.values[key]=value

def test_same_remote_assignment_is_idempotent_and_conflict_rejected():
 q=Queue();q.submit('S7_clean',{},123462);q.submit('S7_clean',{},123462)
 assert len(q.values)==1
 with pytest.raises(ValueError):q.submit('S7_clean',{'ag_context':'affine'},123462)

def test_remote_source_mismatch_rejected_before_download():
 with pytest.raises(ValueError,match='source'):import_arm(SimpleNamespace(source=SOURCE),dict(source='wrong'))


def test_async_publication_freezes_bytes_and_flushes_latest(tmp_path):
 from parallel_suite_io import AsyncIncrementalPublication
 import threading
 class AsyncSuite(AsyncIncrementalPublication,Suite):pass
 s=AsyncSuite(tmp_path);p=s.report/'a.json';p.write_text('{}')
 entered=threading.Event();release=threading.Event();original=s.cloud.resolved_files
 def delayed(dest,files):
  assert all(p.is_relative_to(tmp_path) for p in files.values())
  entered.set();assert release.wait(5);return original(dest,files)
 s.cloud.resolved_files=delayed;s.publish();assert entered.wait(5)
 p.write_text('{"new":1}');s.publish();release.set();s.flush_publication()
 refs=json.loads((s.report/'incremental_cloud_receipts.json').read_text())
 assert refs[str(p.relative_to(tmp_path))]['sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
 assert len(s.cloud.uploads)==2

@pytest.mark.parametrize('member', ['../escape.txt', 'unrelated.txt'])
def test_import_rejects_unassigned_paths(tmp_path,monkeypatch,member):
 import io,tarfile
 import parallel_suite_io as mod
 payload=io.BytesIO()
 with tarfile.open(fileobj=payload,mode='w:gz') as t:
  info=tarfile.TarInfo(member);info.size=1;t.addfile(info,io.BytesIO(b'x'))
 class Fetch:
  def fetch_to_path(self,ref,path):path.write_bytes(payload.getvalue())
 monkeypatch.setattr(mod,'ResolvedFileRef',SimpleNamespace(model_validate=lambda x:x))
 s=SimpleNamespace(source=SOURCE,root=tmp_path,report=tmp_path/REL,cloud=Fetch())
 with pytest.raises(ValueError,match='Unexpected remote path'):import_arm(s,dict(source=SOURCE,label='S7_clean',bundle={}))
 assert not (tmp_path.parent/'escape.txt').exists()

def test_import_round_trip_preserves_receipt_and_rejects_conflict(tmp_path,monkeypatch):
 import io,tarfile
 import parallel_suite_io as mod
 receipt=dict(label='S7_clean',source=SOURCE,config=dict(seed=123462))
 member=str(REL/'S7_clean/result.json');raw=json.dumps(receipt).encode();payload=io.BytesIO()
 with tarfile.open(fileobj=payload,mode='w:gz') as t:
  info=tarfile.TarInfo(member);info.size=len(raw);t.addfile(info,io.BytesIO(raw))
 class Fetch:
  def fetch_to_path(self,ref,path):path.write_bytes(payload.getvalue())
 monkeypatch.setattr(mod,'ResolvedFileRef',SimpleNamespace(model_validate=lambda x:x))
 s=SimpleNamespace(source=SOURCE,root=tmp_path,report=tmp_path/REL,cloud=Fetch())
 done=dict(source=SOURCE,label='S7_clean',bundle={},config=receipt['config'])
 assert import_arm(s,done)==receipt
 (tmp_path/member).write_text('{}')
 with pytest.raises(ValueError,match='overwrite different evidence'):import_arm(s,done)
