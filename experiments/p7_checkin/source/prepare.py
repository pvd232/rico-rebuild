import json,hashlib,os,sys,csv
from pathlib import Path
import numpy as np
p=Path(os.environ['A'])
root=Path('experiments/process_readout')
D=Path('..')
def sha(f):
 with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def metric(x,y):
 def unit(x):
  a=x.astype(float)
  a-=a.mean(1,keepdims=True)
  return a/np.linalg.norm(a,axis=1,keepdims=True)
 return (unit(x)*unit(y)).sum(1)
def logs(f):
 return [json.loads(v) for v in f.read_text().splitlines()][:16]
ref=np.load(p/'g/corrected/work/M/tune_truth.npz')
h=p.parent.parent/'string112-1221-2106/refs/hold.npz'
assert sha(h)=='574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8'
ht=np.load(h)
out={}
metadata={}
display={}
old=json.loads((root/'results.json').read_text())
for k in ['B4','B5','B6','P64','P65','P66','P74','P75','P76']:
 seed=123460+int(k[-1])
 key='b_'+str(seed)
 previous=k.startswith('B') or k=='P64'
 base=p/'scores'/('B'+k[-1])/key
 draws=logs(p.parent/'src/reference.jsonl' if seed==123464 else base/'epochs.jsonl')
 if k=='B4':b=Path(os.environ['W']+'/small/replay/B4')/key
 elif k.startswith('B'):b=base
 elif k=='P64':b=Path(os.environ['W']+'/small/channels/P6')/key
 else:b=D/'scores'/k/key
 if not b.exists():
  print(k,'pending')
  continue
 pred=b/'predictions.npz'
 info=dict(seed=seed,prediction=sha(pred))
 if previous:
  original=old['P6' if k=='P64' else k]
  assert info['prediction']==original['scored_predictions']
  info['previous_run']=original.get('run')
 if not k.startswith('B'):
  spec=json.loads((b.parent/'trial.json').read_text())
  assert spec['seed']==seed and spec['recipe']==old['P6']['trial']['recipe']
  assert spec['process_sha256']==old['P6']['trial']['process_sha256']
  assert spec['driver']==sha(D/'src/g/rtx'/('seven.py' if k.startswith('P7') else 'activity.py'))
  actual=logs(b/'epochs.jsonl')
  assert len(actual)==16 and [v['draws'] for v in actual]==[v['draws'] for v in draws]
  assert len((b/'steps.jsonl').read_text().splitlines())==224
  train=json.loads((b/'training.json').read_text())
  assert not train['HOLD_outcome_access'] and train['selected_epoch']==16
  receipt={r.split()[1]:r.split()[0] for r in (b/'receipt.sha').read_text().splitlines()}
  assert info['prediction']==receipt[pred.name]
  info.update(spec=spec,checkpoint=receipt['model-16.pt'],calibration=train['initialization']['calibration'])
  if not previous:assert json.loads((b/'remote.json').read_text())['sha256']==receipt['model-16.pt']
 with np.load(pred) as r:
  assert np.array_equal(r['tune_names'],ref['perts'])
  names=r['hold_names'].tolist()
  assert len(set(names))==272 and set(names)==set(ht['perts'].tolist())
  hold=metric(r['hold'],ht['historical'][[ht['perts'].tolist().index(q) for q in names]])
  tune=metric(r['tune'],ref['historical'])
  if k=='B4':
   saved=np.load(p.parent/'src/baseline16.npz')['adjusted']
   np.testing.assert_allclose(saved,r['tune'],atol=1e-6,rtol=1e-5)
   tune=metric(saved,ref['historical'])
  if not k.startswith('B'):assert abs(tune.mean()-actual[-1]['adjusted'])<1e-7
 if previous:
  assert abs(tune.mean()-original['tune'])<1e-7 and abs(hold.mean()-original['hold'])<1e-7
 print(k,round(tune.mean(),8),round(hold.mean(),8),flush=True)
 display[k]=dict(tune=tune.mean(),hold=hold.mean())
 out.setdefault('G' if k.startswith('B') else k[:2],[]).append(tune)
 if k.startswith('P7'):
  z=b/'gates.npz'
  assert sha(z)==receipt[z.name]
  info['gates']=sha(z)
  with np.load(z) as g:
   assert np.array_equal(g['names'],ref['perts'])
   np.testing.assert_allclose(tune,g['score'],atol=1e-7,rtol=0)
   for name in ['gate','support','score','zero','fixed','constant','gain']:
    out.setdefault(name,[]).append(g[name])
 metadata[k]=info
(D/'display.json').write_text(json.dumps(display,indent=2))
if len(display)==9:
 np.savez('inputs/process_readout/gates.npz',metadata=json.dumps(metadata),**out)
 (root/'gate_scores.json').write_text(json.dumps(display,indent=2))
 with (root/'gate_pairs.csv').open('w') as f:
  writer=csv.writer(f,lineterminator='\n')
  writer.writerow(['seed','perturbation','channel','support','gate','tune','tune_without','tune_fixed','actual_benefit','fixed_benefit','adaptive_minus_fixed'])
  for i in range(3):
   for q,pert in enumerate(ref['perts']):
    for j,name in enumerate(['Reaction','Complex','Mito','Functional','Machinery','RNA']):
     actual=out['P7'][i][q];z=out['zero'][i][q,j];fix=out['fixed'][i][q,j]
     writer.writerow([123464+i,pert,name,int(out['support'][i][q,j]),out['gate'][i][q,j],actual,z,fix,actual-z,fix-z,actual-fix])

