"""Read-only saved-encoder attention audit; no training or truth access."""
import ast, base64, gzip, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(4)
ROOT = Path('/home/machina/rico-controlstate-stopping-experiment/unified_encoder_panel/36160635802-1')
SOURCE = ROOT/'code/direct_mil_unified_encoder_panel.py'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == '68bae69f17c20a008d979201533af5abe314414ff582bab2388a9a60bbf233e3'
parsed=ast.parse(SOURCE.read_text())
names={'incoming_softmax','RelationGATv2','UnifiedEncoder'}
node=ast.Module(body=[x for x in parsed.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names],type_ignores=[])
exec(compile(node,str(SOURCE),'exec'))
with np.load(ROOT/'assets/assets.npz', allow_pickle=False) as a, np.load(ROOT/'assets/normalizers.npz',allow_pickle=False) as z:
    raw=np.asarray(a['genept'],np.float32); mask=np.asarray(a['genept_mask'],bool)
    transformed=np.zeros_like(raw); transformed[mask]=((raw[mask]-z['genept_mean'])/z['genept_scale']).astype(np.float32)
    features={'genept':torch.as_tensor(transformed)}; masks={'genept':torch.as_tensor(mask)}
    indices={s:torch.as_tensor(a[s+'_indices'].astype(np.int64)) for s in ['fit','tune','hold']}
    adj={r:torch.as_tensor(a['relation_'+r].astype(np.int64)) for r in ['ppi','grn','grn_reverse','go','depmap']}

def descr(v):
    v=v.detach().double().cpu().numpy()
    return {'mean':float(v.mean()),'median':float(np.median(v)),'p10':float(np.percentile(v,10)),'p90':float(np.percentile(v,90)),'min':float(v.min()),'max':float(v.max())}
def spread(x):
    x=x.double(); unit=F.normalize(x,dim=1); n=len(x); s=torch.linalg.svdvals(x-x.mean(0)); e=s.square()
    return {'norm_mean':float(x.norm(dim=1).mean()),'cosine_mean':float((unit.sum(0).square().sum()-n)/(n*(n-1))), 'stable_rank':float(e.sum()/e.max().clamp_min(1e-12))}

out={'scope':'Read-only inference on saved GenePT graph checkpoints at epoch32, all three seeds. No labels read.','runs':{}}
for arm, relations in [('genept_ppi',['ppi']),('genept_hetero',['ppi','grn','grn_reverse','go','depmap'])]:
  for seed in [123460,123461,123462]:
    p=ROOT/'runs'/arm/str(seed)/'32/model.pt'
    state=torch.load(p,map_location='cpu',weights_only=False)['state_dict']
    enc=UnifiedEncoder({'genept':1536},relations)
    enc.load_state_dict({k[len('encoder.'):]:v for k,v in state.items() if k.startswith('encoder.')},strict=True); enc.eval()
    with torch.no_grad():
      m=masks['genept'][:,None].float()
      h=enc.fusion(torch.cat((enc.blocks['genept'](features['genept']*m)*m,m),1))
      projected=enc.channel_projection(h)
      branches=[]; branchstats={}
      for r in relations:
        module=enc.messages[r]; n=len(h); selves=torch.arange(n); src=torch.cat((adj[r][0],selves)); dst=torch.cat((adj[r][1],selves))
        left,right=module.source(h),module.destination(h)
        score=F.leaky_relu(left[src]+right[dst],negative_slope=.2)@module.attention
        alpha=incoming_softmax(score,dst,n)
        eff=torch.zeros(n).index_add_(0,dst,alpha.square()).reciprocal()
        deg=torch.bincount(adj[r][1],minlength=n)
        msg=F.leaky_relu(torch.zeros_like(h).index_add_(0,dst,alpha[:,None]*left[src]),negative_slope=.2)
        torch.testing.assert_close(msg,module(h,adj[r]))
        branches.append(enc.channel_projection(msg))
        branchstats[r]={s:{'self_weight':descr(alpha[-n:][idx]),'effective_neighbors_including_self':descr(eff[idx]),'zero_nonself_degree_fraction':float((deg[idx]==0).float().mean())} for s,idx in indices.items()}
      messages=torch.stack(branches,1)
      pair=torch.cat((projected[:,None].expand_as(messages),messages),2)
      scores=enc.channel_score(F.leaky_relu(pair,negative_slope=.2)).squeeze(-1)
      channel=F.softmax(scores,1)
      mixed=(channel[:,:,None]*messages).sum(1)
      y=enc.graph_update(mixed)
      torch.testing.assert_close(y,enc(features,masks,adj))
      altpair=torch.cat((torch.randn_like(projected)[:,None].expand_as(messages)*20,messages),2)
      altchannel=F.softmax(enc.channel_score(F.leaky_relu(altpair,negative_slope=.2)).squeeze(-1),1)
    # Float64 isolated gradients avoid attributing floating-point cancellation noise to signal.
    self64=projected.double().detach().requires_grad_(); msg64=messages.double().detach()
    weight=enc.channel_score.weight.double().detach().requires_grad_()
    cat=torch.cat((self64[:,None].expand_as(msg64),msg64),2)
    c64=F.softmax(F.linear(F.leaky_relu(cat,negative_slope=.2),weight).squeeze(-1),1)
    diagnostic=(c64*torch.arange(len(relations),dtype=torch.float64)[None,:]).sum()
    diagnostic.backward()
    q={s:{'pre_graph':spread(h[idx]),'weighted_branches':spread(mixed[idx]),'post_graph':spread(y[idx]),
          'channels':{r:{'weight_mean':float(channel[idx,j].mean()),'winner_fraction':float((channel[idx].argmax(1)==j).float().mean())} for j,r in enumerate(relations)},
          'effective_channels':descr(channel[idx].square().sum(1).reciprocal())} for s,idx in indices.items()}
    out['runs'][arm+'/'+str(seed)]={'checkpoint_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'split':q,'relations':branchstats,
       'direct_self_cancellation':{'changed_self_max_channel_weight_change_float32':float((channel-altchannel).abs().max()),'isolated_self_grad_abs_max_float64':float(self64.grad.abs().max()),'self_half_score_weight_grad_abs_max_float64':float(weight.grad[:,:128].abs().max()),'message_half_score_weight_grad_abs_max_float64':float(weight.grad[:,128:].abs().max())}}
    print('AUDITED',arm,seed,flush=True)
print('ATTENTION_AUDIT_B64',base64.b64encode(gzip.compress(json.dumps(out).encode())).decode(),flush=True)
