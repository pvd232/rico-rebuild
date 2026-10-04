import argparse,json,pathlib,torch,numpy as np
from rico.experiments.archive import direct_mil_intervention_closeout as c
p=c.original
out=pathlib.Path('/home/machina/rico-controlstate-stopping-experiment/intervention_panel/36191366962-1')
a=argparse.Namespace(out=out,chunk_size=32,original=p.frozen.control.ORIGINAL,cache=p.panel.CACHE,stack=p.panel.SOURCE/'stack',freeze=pathlib.Path('configs/frozen_direct_mil_1500_clean_2026-09-25.json'))
a.assets,a.asset_metadata=a.original/'assets/assets.npz',a.original/'assets/metadata.json'
a.deg,a.deg_metadata=p.base.EXP/'sparse_hetero_inputs/deg_assets.npz',p.base.EXP/'sparse_hetero_inputs/metadata.json'
data=p.prepare(a,verification=True)
with np.load(data['scoring'],allow_pickle=False) as z: truths={'fit':data['truth_fit'],'tune':data['truth_tune'],'hold':z['global_delta_hold'].copy()}
freeze=p.panel.read_json(out/'tune_freeze.json'); report={}
for arm in p.ARMS:
 model,folder=p.load_model(a,data,arm,freeze['steps'][arm]); reference,_,_=p.predictions(model,arm,data,32)
 saved={}
 for split in p.SPLITS:
  with np.load(folder/(split+'.npz'),allow_pickle=False) as z: saved[split]={k:z[k].copy() for k in z.files}
 repeated,_,_=p.predictions(model,arm,data,32)
 report[arm]={'saved_replay':c.compare(saved,reference,truths),'repeat':c.compare(reference,repeated,truths)}
 if arm=='late':
  try: report['late_diagnostics']=c.late_diagnostics(model,data,a,truths)
  except Exception as e: report['late_diagnostics_error']=repr(e)
 del model
p.base.write_json(out/'replay_probe.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='late_diagnostics'}),flush=True)
