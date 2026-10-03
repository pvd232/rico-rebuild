"""Use the second GPU's idle interval for independent S7-clean confirmation."""
from pathlib import Path
import fcntl,json,os,signal,time,traceback
from viper import execution
from rico.commands.run_architecture_suite import Suite
from parallel_suite_io import Exchange,write,NAME,REL
root=Path('/home/machina/rico-clean-suite');report=root/REL;q=Exchange();suite=Suite(root,NAME)
lock=(report/'parallel_confirmation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
worker=json.loads((report/'parallel_worker_status.json').read_text());pid=worker['pid']
assert worker['status']=='ready'
assert b'parallel_suite_worker.py' in Path('/proc',str(pid),'cmdline').read_bytes()
paused=False
def cancel(*args):raise KeyboardInterrupt('Confirmation interrupted')
signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
try:
 paused=True;os.kill(pid,signal.SIGSTOP)
 current=json.loads((report/'parallel_worker_status.json').read_text())
 assert current['status']=='ready'
 assert not Path('/proc',str(pid),'task',str(pid),'children').read_text().strip()
 active=dict(worker,status='independent_confirmation',arm='S7_clean',confirmation_pid=os.getpid(),time=time.time())
 write(report/'parallel_worker_status.json',active);q.put('worker_status.json',active)
 info=json.loads((report/'S7_clean/result.json').read_text());exp=NAME+'_s7_clean'
 result=execution.benchmark(root,root/info['candidate'],root/'benchmarks'/(exp+'.spec.yaml'))
 if result.status!='verified':raise RuntimeError('Independent clean confirmation failed')
 path=result.path;rel=str(path.relative_to(root))
 refs=suite.cloud.resolved_files(suite.destination,{rel:path})
 for ref in refs.values():suite.cloud.verify_file(ref)
 receipt=dict(status='verified',path=rel,reference=result.reference.model_dump(mode='json'),file=refs[rel].model_dump(mode='json'),host=os.uname().nodename,time=time.time())
 write(report/'S7_clean/parallel_confirmation.json',receipt);q.put('confirmation/S7_clean.json',receipt,create=True)
 print('INDEPENDENT_CLEAN_VERIFIED',json.dumps(receipt),flush=True)
except BaseException:
 q.put('confirmation/S7_clean.failure.json',dict(traceback=traceback.format_exc(),time=time.time()));raise
finally:
 if paused:
  try:
   write(report/'parallel_worker_status.json',dict(worker,time=time.time()))
   q.put('worker_status.json',dict(worker,time=time.time()))
  finally:os.kill(pid,signal.SIGCONT)
