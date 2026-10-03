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
  entered.set();assert release.wait(5);return original(dest,files)
 s.cloud.resolved_files=delayed;s.publish();assert entered.wait(5)
 p.write_text('{"new":1}');s.publish();release.set();s.flush_publication()
 refs=json.loads((s.report/'incremental_cloud_receipts.json').read_text())
 assert refs[str(p.relative_to(tmp_path))]['sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
 assert len(s.cloud.uploads)==2
