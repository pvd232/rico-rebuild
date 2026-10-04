"""Run explicitly assigned independent arms on the second L4, once per lease."""
from pathlib import Path
import argparse,fcntl,json,os,subprocess,time,traceback
from rico.commands import run_architecture_suite as controller
from parallel_suite_io import Exchange,IncrementalPublication,export_arm,write,SOURCE,NAME,REL

class RemoteSuite(IncrementalPublication,controller.Suite):pass

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
 report=root/REL;report.mkdir(parents=True,exist_ok=True)
 lock=(report/'parallel_worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()==SOURCE
 controller.BASE.update(minimum_passes=0,plateau_patience=3)
 queue=Exchange();suite=RemoteSuite(root,NAME)
 def status(value,**kw):
  row=dict(status=value,host=os.uname().nodename,pid=os.getpid(),time=time.time(),**kw)
  write(report/'parallel_worker_status.json',row);queue.put('worker_status.json',row)
 status('ready')
 while True:
  if queue.get('stop.json'):
   status('finished');return
  for label in queue.jobs():
   if queue.get('done/'+label+'.json') or queue.get('leases/'+label+'.json'):continue
   job=queue.get('jobs/'+label+'.json')
   if job['source']!=SOURCE or job['minimum_passes']!=0 or job['plateau_patience']!=3:raise ValueError('Wrong source or stopping policy')
   queue.put('leases/'+label+'.json',dict(host=os.uname().nodename,pid=os.getpid(),time=time.time()),create=True)
   try:
    owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if owners:raise RuntimeError('Second GPU already has a compute process')
    status('training',arm=label)
    result=suite.arm(label,job['architecture'],job['seed'])
    done=export_arm(suite,result);queue.put('done/'+label+'.json',done,create=True)
    status('ready',last_completed=label)
   except BaseException:
    failure=dict(arm=label,time=time.time(),traceback=traceback.format_exc());queue.put('failed/'+label+'.json',failure)
    status('failed',**failure);raise
  time.sleep(10)

if __name__=='__main__':main()
