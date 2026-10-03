"""Read-only Actions observer for the second L4; never launches training."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,time
report=Path('/home/machina/rico-clean-suite/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/rico_clean_suite_20261003')
out=Path('parallel-observer-output');out.mkdir(exist_ok=True)
while True:
 status=json.loads((report/'parallel_worker_status.json').read_text())
 arms=[json.loads(p.read_text()) for p in sorted(report.glob('*/result.json'))]
 state=dict(time=datetime.now(timezone.utc).isoformat(),worker=status,arms=[{k:a[k] for k in ('label','tune','completed_passes','selected_epoch','termination','source')} for a in arms])
 try:state['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader'],text=True,timeout=10).strip()
 except subprocess.SubprocessError:state['gpu']='unavailable'
 (out/'latest.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state),flush=True)
 lines=['## Second L4 progress','',state['time'],'','Worker: `'+json.dumps(status)+'`.','','| Arm | TUNE PD | Passes | Selected | Termination |','|---|---:|---:|---:|---|']
 for a in arms:lines.append(f"| {a['label']} | {a['tune']:.9f} | {a['completed_passes']} | {a['selected_epoch']} | {a['termination']} |")
 lines+=['','TUNE only for selection; HOLD remains diagnostic. No minimum passes, patience 3, maximum 32.']
 text='\n'.join(lines)+'\n';(out/'progress.md').write_text(text)
 if os.environ.get('GITHUB_STEP_SUMMARY'):Path(os.environ['GITHUB_STEP_SUMMARY']).write_text(text)
 if status['status']=='failed':raise RuntimeError('Remote worker failed')
 if status['status']=='finished':break
 if not Path('/proc',str(status['pid'])).exists():raise RuntimeError('Remote worker disappeared')
 time.sleep(60)
