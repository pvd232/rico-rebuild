"""Archived CUDA worker. Run from a staged directory with a single checkpoint family."""
import json,time,torch
import numpy as np
from projection import sha,features
from plan import P,PROTOCOL
from fit import target,continue_fit
from gates import preflight
from unittest.mock import patch

@torch.no_grad()
def run(group,arms,base_dir):
 from rico.domain.mil import inference as inf
 from rico.domain.mil.inputs import load_response_data,read_manifest,proxy_geometry
 from rico.domain.mil.config import ModelConfig
 from rico.domain.mil.model import construct_model
 from rico.domain.mil.serialization import seed_all
 from arm import raw_fit
 from arm.trial.off_basis import recover
 keys=group.split(',')
 name=keys[0].split('_')[0]
 assert name in P['static'] and all(k.split('_')[0]==name for k in keys)
 root=base_dir/'new'
 src=root/'sensitivity/independent'
 assert inf.TEMPERATURE_MULTIPLIER==.975
 torch.cuda.init()
 seed_all(123464)
 assert sha(src/'manifest.json')==P['manifest_sha256']
 assert sha(src/'response_data.pt')==json.loads((src/'manifest.json').read_text())['files']['response_data']['sha256']
 assert sha(root/'noise.npz')==P['noise_sha256']
 data=load_response_data(src/'response_data.pt',read_manifest(src/'manifest.json'))
 interaction=data.identity
 assert interaction.shape==(2057,112) and data.fit_truth.shape==(1703,5000)
 noise=np.load(root/'noise.npz')
 np.testing.assert_array_equal(noise['perts'],data.perturbations['fit'])
 direct=torch.tensor(noise['weight'],device='cuda')
 assert sha(base_dir/"priors.npz")==P["prior_sha256"]
 x=features(base_dir/"priors.npz").cuda()
 t=target(data.fit_truth)
 print('resident',name,x.shape,time.ctime())
 for key in keys:
  seed=int(key.split('_')[1]);seed_all(seed)
  p=base_dir/key
  spec=json.loads((p/'spec.json').read_text())
  assert spec['manifest']==sha(src/'manifest.json')==P['manifest_sha256']
  assert sha(p/'model.pt')==P['checkpoints'][key]['model_sha256']
  ck=torch.load(p/'model.pt',map_location='cuda',weights_only=True)
  assert ck['epoch']==16 and ck['seed']==seed
  st=ck['dependency'];data.identity=torch.cat([st['family'],interaction],1)
  data.prepared_proxy_geometry=proxy_geometry(data.episodes,data.split_rows,st)
  env=data.environment(st)
  model,_=construct_model(data,env,seed,ck['program_rank'],ck['propagation_depth'],ModelConfig(**ck['architecture']))
  model.register_buffer('step_x',x,persistent=False)
  for k in ('step_weight','step_head'):model.register_parameter(k,torch.nn.Parameter(torch.empty_like(ck['model'][k])))
  model.dynamic_proxy=True
  model.load_state_dict(ck['model'],strict=True)
  model.eval().requires_grad_(False)
  assert model.core.active[0]==P['static'][name] and all(model.core.active[1:])
  print('checkpoint',key,time.ctime())
  old=ck['model']['step_weight']
  wp=base_dir/'prev/out'/(key+'.pt')
  assert sha(wp)==P['checkpoints'][key]['W180_sha256']
  new=torch.load(wp,map_location='cuda',weights_only=True)
  assert new.shape==old.shape==(6766,256) and not torch.equal(old,new)
  assert sha(wp.with_suffix(".npz"))==P["reference_predictions"][key]
  previous=np.load(wp.with_suffix('.npz'))
  def predict():
   results={}
   for sp in ['tune','hold']:
    seen=[]
    def combine(base,w,bank):
     z=w*direct[None]
     seen.append(w)
     return recover(base,z/z.sum(1,keepdim=True),bank)
    with patch.object(inf,'recover',combine):
     value=inf.predict_split(model,env,sp)
    assert value.isfinite().all()
    results[sp]=value.cpu().numpy()
    results[sp+'_names']=np.asarray(data.perturbations[sp])
    results[sp+'_weights']=torch.cat(seen).cpu().numpy()
   return results
  for step,w in [('0',old),('180',new)]:
   model.step_weight.copy_(w)
   pred=predict()
   for sp in ['tune','hold']:
    assert np.array_equal(pred[sp+'_names'],previous[sp+'_names'])
    assert np.array_equal(pred[sp],previous[sp+step]),(key,sp,step)
  model.step_weight.copy_(new)
  gates=preflight(model,env,seed,t)
  gates['parity']=True
  ops=[n for n,a in zip(model.core.layers[0].messages,model.core.active,strict=True) if a]
  assert list(model.core.layers[0].messages)==list(model.core.layers[1].messages)
  for arm in arms:
   spec_arm=P['arms'][arm]
   folder=base_dir/'output'/key/arm
   folder.mkdir(exist_ok=False,parents=True)
   seed_all(seed)
   model.load_state_dict(ck['model'],strict=True)
   initial=new if spec_arm['initial_W']==180 else old
   model.step_weight.copy_(initial)
   trace=[]
   names=continue_fit(model,env,arm,seed,t,trace)
   assert len(trace)==spec_arm['updates']
   model.eval().requires_grad_(False)
   results=predict()
   if arm in ('R','W180'):
    suffix='0' if arm=='R' else '180'
    assert all(np.array_equal(results[sp],previous[sp+suffix]) for sp in ['tune','hold'])
   changed=[k for k,w in model.state_dict().items()
            if not torch.equal(w,initial if k=='step_weight' else ck['model'][k])]
   assert set(changed)<=set(names)
   assert ('step_weight' in changed)==('W' in spec_arm['train'])
   if 'G' in spec_arm['train']:
    assert all(any(k.startswith(f'core.layers.{i}.messages.') for k in changed) for i in [0,1])
   np.savez(folder/'predictions.npz',**results)
   torch.save({k:model.state_dict()[k].cpu() for k in names},folder/'delta_state.pt')
   receipt=dict(key=key,arm=arm,seed=seed,static=P["static"][name],active_ops=ops,**P["checkpoints"][key],preflight=gates,trainable=names,changed=changed,
                steps=trace,protocol=PROTOCOL,
                files={n:sha(folder/n) for n in ['predictions.npz','delta_state.pt']})
   (folder/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
   print('saved',key,arm,flush=True)
