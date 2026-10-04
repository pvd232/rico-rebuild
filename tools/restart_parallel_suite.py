"""Resume the parallel controller from verified receipts after an orchestration failure."""
from pathlib import Path
import json,os,time,traceback
from resume_parallel_suite import ParallelSuite,controller
from parallel_suite_io import write
root=Path('/home/machina/rico-clean-suite');suite=ParallelSuite(root,'rico_clean_suite_20261003')
status=json.loads((suite.report/'status.json').read_text())
assert status['status']=='failed',status
controller.BASE.update(minimum_passes=0,plateau_patience=3)
original_write=controller.write

def policy_write(path,value):
 if path.name=='status.json' and value.get('status')=='training':value=dict(value,minimum_passes=0,plateau_patience=3)
 original_write(path,value)
controller.write=policy_write
write(suite.report/'status.json',dict(status='resuming_parallel',pid=os.getpid(),source=suite.source,started_at=time.time()))
write(suite.report/'postflight_status.json',dict(status='waiting_for_controller',pid=os.getpid()))
try:
 suite.run();suite.flush_publication();suite.queue.put('stop.json',dict(reason='All remote arms imported and preserved',time=time.time()))
except BaseException:
 write(suite.report/'parallel_restart_failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
 write(suite.report/'status.json',dict(status='failed',source=suite.source,time=time.time()));raise
