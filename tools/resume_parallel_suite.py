"""Parallel execution without changing training source, budgets or comparisons."""
from pathlib import Path
import argparse,json,os,signal,time,traceback
from resume_no_minimum import EarlyStoppingSuite,adopt_finished_arm,audit,alive,controller
from parallel_suite_io import Exchange,AsyncIncrementalPublication,import_arm,write

class ParallelSuite(AsyncIncrementalPublication,EarlyStoppingSuite):
 def __init__(self,*args):super().__init__(*args);self.queue=Exchange()
 def choose(self,baseline,candidates):
  selected=super().choose(baseline,candidates);self.selected_architecture=self.architecture(selected);return selected
 def arm(self,label,architecture,seed=123460,reference=None):
  if label=='S7_clean' and not (self.report/'S7_combined/result.json').exists():
   # This pair is independent: train the combined arm locally while the clean
   # arm is already running remotely; preserve the same paired comparison.
   super().arm('S7_combined',self.selected_architecture,123462)
   self.results.pop()  # The original ordered call records it once after clean.
  if label=='S8_full':
   self.queue.submit('S8_no_graph',dict(architecture,heterograph_enabled=False,program_enabled=True),123463)
   self.queue.submit('S8_neither',dict(architecture,heterograph_enabled=False,program_enabled=False),123463)
  if label in ('S7_clean','S8_no_graph','S8_neither') and not (self.report/label/'result.json').exists():
   if reference is not None:raise ValueError('Remote arm unexpectedly requires reference curve')
   self.queue.submit(label,architecture,seed)
   write(self.report/'status.json',dict(status='waiting_for_parallel_arm',arm=label,pid=os.getpid(),source=self.source,started_at=time.time(),minimum_passes=0,plateau_patience=3,budget=32))
   deadline=time.monotonic()+3600
   while True:
    failure=self.queue.get('failed/'+label+'.json')
    if failure:raise RuntimeError('Remote arm failed: '+json.dumps(failure))
    done=self.queue.get('done/'+label+'.json')
    if done:
     expected=dict(controller.BASE,**architecture,seed=seed)
     if done['config']!=expected:raise ValueError('Remote arm configuration differs')
     import_arm(self,done);break
    if time.monotonic()>deadline:raise TimeoutError('Remote arm unavailable '+label)
    time.sleep(10)
  return super().arm(label,architecture,seed,reference)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--old-controller',type=int,required=True);a=p.parse_args()
 suite=ParallelSuite(a.root,'rico_clean_suite_20261003');status=json.loads((suite.report/'status.json').read_text())
 if status.get('pid')!=a.old_controller or status['status']!='training':raise RuntimeError('Old controller changed')
 if b'resume_no_minimum.py' not in Path('/proc',str(a.old_controller),'cmdline').read_bytes():raise RuntimeError('Unexpected old controller')
 if not all(audit(json.loads(p.read_text()))['selected_checkpoint_unchanged'] for p in suite.report.glob('*/result.json')):raise RuntimeError('Completed checkpoint differs under stopping rule')
 children=Path('/proc',str(a.old_controller),'task',str(a.old_controller),'children').read_text().split()
 if len(children)!=1:raise RuntimeError('Expected one publisher')
 old_stopped=False;old_terminated=False
 try:
  os.kill(a.old_controller,signal.SIGSTOP);old_stopped=True
  if json.loads((suite.report/'status.json').read_text())['arm']!=status['arm']:raise RuntimeError('Arm changed at handoff')
  write(suite.report/'status.json',dict(status, status='parallel_handoff',pid=os.getpid()))
  # The clean baseline is independent of choices made in steps 4–6.
  suite.queue.submit('S7_clean',{},123462)
  deadline=time.monotonic()+3600
  while any(alive(pid) for pid in children):
   if time.monotonic()>deadline:raise TimeoutError('Current publisher did not finish')
   time.sleep(5)
  os.kill(a.old_controller,signal.SIGKILL);old_terminated=True
  adopt_finished_arm(suite,status['arm'])
  controller.BASE.update(minimum_passes=0,plateau_patience=3)
  original_write=controller.write
  def policy_write(path,value):
   if path.name=='status.json' and value.get('status')=='training':value=dict(value,minimum_passes=0,plateau_patience=3)
   original_write(path,value)
  controller.write=policy_write
  suite.run();suite.flush_publication();suite.queue.put('stop.json',dict(reason='All assigned architecture arms imported and preserved',time=time.time()))
 except BaseException:
  write(suite.report/'parallel_handoff_failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
  if old_stopped and not old_terminated:
   write(suite.report/'status.json',status);os.kill(a.old_controller,signal.SIGCONT)
  else:write(suite.report/'status.json',dict(status='failed',source=suite.source,time=time.time()))
  raise

if __name__=='__main__':main()
