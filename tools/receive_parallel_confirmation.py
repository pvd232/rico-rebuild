"""Bring verified remote confirmation evidence into the primary report."""
from pathlib import Path
import json,time
from rico.commands.run_architecture_suite import Suite
from viper.references import ResolvedFileRef
from parallel_suite_io import Exchange,NAME,write,digest
root=Path('/home/machina/rico-clean-suite');suite=Suite(root,NAME);q=Exchange();deadline=time.monotonic()+3600
while True:
 failed=q.get('confirmation/S7_clean.failure.json')
 if failed:write(suite.report/'parallel_confirmation_failure.json',failed);raise RuntimeError('Remote confirmation needs repair')
 record=q.get('confirmation/S7_clean.json')
 if record:
  assert record['status']=='verified'
  path=root/record['path'];assert path.resolve().is_relative_to(root)
  if path.exists():assert digest(path)==record['file']['sha256']
  else:suite.cloud.fetch_to_path(ResolvedFileRef.model_validate(record['file']),path)
  write(suite.report/'S7_clean/parallel_confirmation.json',record)
  target=suite.report/'confirmations.json';current=json.loads(target.read_text()) if target.exists() else {}
  current['S7_clean']={k:record[k] for k in ('status','path','reference','host')};write(target,current)
  print('REMOTE_CONFIRMATION_IMPORTED',record['path'],flush=True);break
 if time.monotonic()>deadline:raise TimeoutError('Remote confirmation did not finish')
 time.sleep(15)
