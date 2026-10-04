"""FIT-only identity-held-out test of process information, using resident CUDA ridge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from rico.domain.archive.mechanism_activity import MechanismActivity

ROOT=Path('/home/machina/rico-controlstate-stopping-experiment')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pd(x,y):
    x=x-x.mean(-1,keepdim=True);y=y-y.mean(-1,keepdim=True)
    return (x*y).sum(-1)/(x.norm(dim=-1)*y.norm(dim=-1)).clamp_min(1e-8)

@torch.no_grad()
def rewire(q,n,nq,ns,seed):
    """Parallel double-edge swaps; preserve BOTH bipartite degree sequences."""
    q=q.clone();n=n.clone();gen=torch.Generator(device='cuda').manual_seed(seed)
    occupied=torch.zeros(nq*ns,device='cuda',dtype=torch.bool);occupied[q*ns+n]=True
    original=occupied.clone()
    for _ in range(12):
        order=torch.randperm(len(q),device='cuda',generator=gen)[:len(q)//2*2].reshape(-1,2)
        a,b=order.unbind(1);qa,qb=q[a],q[b];na,nb=n[a],n[b]
        ca,cb=qa*ns+nb,qb*ns+na
        proposed=torch.cat((ca,cb));_,inv,count=torch.unique(proposed,return_inverse=True,return_counts=True)
        unique=(count[inv]==1).reshape(2,-1).all(0)
        ok=(qa!=qb)&(na!=nb)&~occupied[ca]&~occupied[cb]&unique
        a,b=a[ok],b[ok];na,nb=n[a].clone(),n[b].clone()
        occupied[q[a]*ns+na]=False;occupied[q[b]*ns+nb]=False
        n[a]=nb;n[b]=na
        occupied[q[a]*ns+nb]=True;occupied[q[b]*ns+na]=True
    before=original.reshape(nq,ns);after=occupied.reshape(nq,ns)
    torch.testing.assert_close(before.sum(0),after.sum(0),rtol=0,atol=0)
    torch.testing.assert_close(before.sum(1),after.sum(1),rtol=0,atol=0)
    return q,n,dict(edges=len(q),changed_fraction=float((after&~before).sum()/max(len(q),1)))

@torch.no_grad()
def center(kernel,train,test):
    tt=kernel[train][:,train];et=kernel[test][:,train]
    mu=tt.mean(0);grand=mu.mean()
    tt=tt-mu[None]-mu[:,None]+grand
    et=et-mu[None]-et.mean(1,keepdim=True)+grand
    scale=tt.diag().mean().clamp_min(1e-8)
    return tt/scale,et/scale

@torch.no_grad()
def predict(kernels,train,test,y,lambdas):
    blocks=[center(k,train,test) for k in kernels]
    tt=sum(x[0] for x in blocks)/len(blocks);et=sum(x[1] for x in blocks)/len(blocks)
    mu=y[train].mean(0);target=y[train]-mu
    n=len(train);eye=torch.eye(n,device='cuda')
    mat=tt[None]+(lambdas*n)[:,None,None]*eye
    chol,info=torch.linalg.cholesky_ex(mat)
    torch._assert_async((info==0).all(),'Ridge Cholesky failed')
    coef=torch.cholesky_solve(target.expand(len(lambdas),-1,-1).contiguous(),chol)
    return torch.matmul(et,coef)+mu

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    started=time.perf_counter()
    gp=ROOT/'direct_mil_mechanisms/36715056818-1/mechanism_graph.npz'
    tp=ROOT/'direct_mil_external_splits/36560927982-1/expanded/truth/fit.npz'
    ap=ROOT/'direct_mil_identity/sources_v1/features.npz'
    graph=dict(np.load(gp,allow_pickle=False));truth=dict(np.load(tp,allow_pickle=True));annotations=dict(np.load(ap,allow_pickle=True))
    assert sha(gp)=='bf5ea1c8aabe70df381d64f1ceb98a7dd94800a656db3b2ed3433e17d230abb5'
    assert sha(ap)=='ea61fcbde4716ca8629ac97566a86f9a2c41b12d4d65f4b00c0da6ba8c4a428b'
    rows=np.flatnonzero(graph['splits']=='fit');np.testing.assert_array_equal(truth['perts'],graph['perturbations'][rows])
    y=torch.as_tensor(truth['historical'],device='cuda',dtype=torch.float32);nf=len(y)
    nq=len(graph['hgnc_ids']);ns=len(graph['state_ids']);fi=torch.as_tensor(rows,device='cuda')
    out=dict(revision=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],device=torch.cuda.get_device_name(),
        inputs={str(p):sha(p) for p in (gp,tp,ap)},protocol=dict(
        target='Direct prediction of 5000-gene perturbation responses; no cached response basis, teacher, Family64, control shift, checkpoint prediction or residual target.',
        splits='Three identity-held-out folds INSIDE FIT; ridge selection only on a nested 20% validation subset of the training identities. TUNE/HOLD outcome files are never opened.',
        representations='Uncompressed role-specific direct process membership; untrained current 12-step propagated states; raw existing annotation feature blocks.',
        null='Two independent role-specific bipartite double-edge rewires; exact perturbation degree, process degree and zero-coverage match. Not an output-column permutation.',
        decoder='Identical linear ridge expression map and intercept; block centering/scaling and response mean fit separately inside each fold. All 5000 output genes; no response compression.',
        interpretation='A limited information test, not a neural accuracy experiment or paper holdout result. Propagation comparison changes the representation including its role combination; it does not isolate one normalization coefficient.'),
        uncertainty='Paired identity bootstrap conditional on these fixed cross-validation fits; does not include training-seed or fold-selection variability.',
        annotation_blocks=['HGNC family groups','domains','Reactome membership','localization','sequence'],
        null_receipts={},folds=[],arms={})
    kernels={name:torch.zeros((nq,nq),device='cuda') for name in ('direct','rewired_1','rewired_2')}
    coverage=torch.zeros(nq,device='cuda',dtype=torch.bool)
    for role in range(7):
        keep=graph['seed_role']==role
        q=torch.as_tensor(graph['seed_query'][keep],device='cuda');n=torch.as_tensor(graph['seed_node'][keep],device='cuda')
        if not len(q):continue
        unique=torch.unique(n,sorted=True);n=torch.searchsorted(unique,n);width=len(unique)
        edge=torch.unique(q*width+n);q=torch.div(edge,width,rounding_mode='floor');n=edge%width
        coverage[q]=True
        choices=[('direct',q,n)]
        for i in (1,2):
            qr,nr,receipt=rewire(q,n,nq,width,90171+113*role+1009*i)
            out['null_receipts'][str(role)+'_'+str(i)]=receipt;choices.append(('rewired_'+str(i),qr,nr))
        for label,qr,nr in choices:
            x=torch.zeros((nq,width),device='cuda');x[qr,nr]=1.
            kernels[label].add_(x@x.T)
    # Row normalization depends only on each intervention's biological inputs.
    for name,k in kernels.items():
        norm=k.diag().clamp_min(1).sqrt();kernels[name]=(k/norm[:,None]/norm[None]) [fi][:,fi]
    out['direct_coverage_FIT']=int(coverage[fi].sum())
    model=MechanismActivity(graph);model.execution='fused';model.eval()
    states=torch.cat([model.states(ix) for ix in fi.split(256)])
    norms=states.norm(dim=1,keepdim=True).clamp_min(1e-12)
    states=states/norms;kernels['propagated']=states@states.T
    del states,model
    lookup={v:i for i,v in enumerate(annotations['hgnc_ids'].astype(str))}
    ax=np.array([lookup[str(v)] for v in graph['hgnc_ids'][rows]])
    raw=[]
    for name in ('family','domain','reactome','localization','sequence'):
        x=torch.as_tensor(annotations[name][ax],device='cuda',dtype=torch.float32)
        x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-12);raw.append(x@x.T)
    kernels['annotations']=sum(raw)/len(raw);del raw
    definitions=dict(annotations=['annotations'],direct=['direct'],rewired_1=['rewired_1'],rewired_2=['rewired_2'],
        propagated=['propagated'],annotations_direct=['annotations','direct'],
        annotations_rewired_1=['annotations','rewired_1'],annotations_rewired_2=['annotations','rewired_2'])
    prediction={k:torch.zeros_like(y) for k in definitions};mean_prediction=torch.zeros_like(y)
    folds=torch.randperm(nf,device='cuda',generator=torch.Generator(device='cuda').manual_seed(881791)).tensor_split(3)
    lambdas=torch.tensor([.0001,.001,.01,.1,1.],device='cuda')
    for f,test in enumerate(folds):
        train=torch.cat([folds[i] for i in range(3) if i!=f])
        order=torch.randperm(len(train),device='cuda',generator=torch.Generator(device='cuda').manual_seed(98171+f))
        inner=train[order[len(train)//5:]];validation=train[order[:len(train)//5]]
        row=dict(fold=f,train=len(train),test=len(test),selected_lambda={})
        mean_prediction[test]=y[train].mean(0)
        for name,blocks in definitions.items():
            selected=[kernels[k] for k in blocks]
            candidate=predict(selected,inner,validation,y,lambdas)
            scores=pd(candidate,y[validation][None]).mean(1)
            best=scores.argmax();lam=lambdas[best].reshape(1)
            prediction[name][test]=predict(selected,train,test,y,lam)[0]
            row['selected_lambda'][name]=float(lam[0])
        out['folds'].append(row);print('INFORMATION_FOLD',json.dumps(row),flush=True)
    base=pd(mean_prediction,y);scores={name:pd(v,y) for name,v in prediction.items()}
    out['mean_response_PD']=float(base.mean())
    for name,v in scores.items():out['arms'][name]=dict(PD=float(v.mean()),delta_mean=float((v-base).mean()),MSE=float((prediction[name]-y).square().mean()))
    gen=torch.Generator(device='cuda').manual_seed(81919);boots=torch.randint(nf,(2000,nf),device='cuda',generator=gen)
    out['paired_comparisons']={}
    for left,right in [('direct','rewired_1'),('direct','rewired_2'),('annotations_direct','annotations'),
                       ('annotations_direct','annotations_rewired_1'),('annotations_direct','annotations_rewired_2'),('direct','propagated')]:
        d=scores[left]-scores[right];ci=torch.quantile(d[boots].mean(1),torch.tensor([.025,.975],device='cuda'))
        out['paired_comparisons'][left+'_minus_'+right]=dict(mean=float(d.mean()),interval95=ci.cpu().tolist())
    out.update(status='complete',seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
    np.savez_compressed(a.out/'per_identity_scores.npz',perts=truth['perts'],mean_response=base.cpu().numpy(),**{k:v.cpu().numpy() for k,v in scores.items()})
    (a.out/'information.json').write_text(json.dumps(out,indent=2)+'\n')
    print('INFORMATION_RESULT',json.dumps(out),flush=True)

if __name__=='__main__':main()

