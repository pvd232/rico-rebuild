"""Full-support extension of the successful two-step response-seeded PPI GNN.

Actions L4 only. Preserve the common biological176 in the clean reference;
append an auxiliary response64 graph message to the student, as in the old
KNN-PPI experiment. Teacher/similarity do not receive a different prior stack.
This is the old residual operator, not an Exphormer/TxPert claim.
"""
from __future__ import annotations
import argparse,csv,gc,gzip,math,os,re,shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_coherent_branches as b

p,c,t,d,s,R=b.p,b.c,b.t,b.d,b.s,b.R
PARENT=p.a.EXP/'direct_mil_coherent/36360601436-1'
SOURCES=p.a.EXP/'direct_mil_coherent/36360348028-1'
MODE='graph_separate'
ARMS=('fixed_message','learned_message')
CHECKPOINTS=(8,16)


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False)
    for root in (PARENT,SOURCES):
        assert c.panel.read_json(root/'runner_verification.json')['maximum_absolute_error']==0.
        assert c.panel.read_json(root/'cloud_results.ref.json')['all_cloud_files_verified']
    for name in ('fixed','inputs'):
        shutil.copytree(PARENT/name,args.out/name,copy_function=os.link)
    for name in ('identities','teachers'):
        shutil.copytree(PARENT/name/MODE,args.out/name/MODE,copy_function=os.link)
    shutil.copytree(SOURCES/'sources',args.out/'sources',copy_function=os.link)
    shutil.copyfile(PARENT/'source_registry.json',args.out/'source_registry.json')
    (args.out/'code').mkdir();(args.out/'graph').mkdir()
    for r in c.panel.read_json(args.out/'sources/receipts.json'):
        assert c.base.sha(args.out/r['relative_path'])==r['sha256']
    data=b.data_for(args.out,MODE);model=b.initialize(123460,data)
    reference=PARENT/'arms/graph_separate_e8_s123460'
    model.load_state_dict(torch.load(reference/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
    actual,_=c.pop.predict(model,data)
    for split in d.SPLITS:
        for k,v in c.load(reference/(split+'.npz')).items():np.testing.assert_array_equal(v,actual[split][k])
    shutil.copytree(reference,args.out/'reference',copy_function=os.link)
    c.write(args.out/'baseline_replay.json',{'maximum_absolute_error':0.,'TUNE':.35698501533570315,'HOLD':.5747817307733776,
        'checkpoint_sha256':c.base.sha(reference/'model.pt'),'parent_viper':c.panel.read_json(PARENT/'cloud_results.ref.json')['snapshot']})
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'arms':ARMS,'checkpoints':CHECKPOINTS,'seed':123460,
        'reference':'Clean common biological176 graph/non-graph identity, canonical HOLD0.5747817307733776',
        'preserved_old_operator':{'KNN_k':16,'KNN_temperature':.18,'message_steps':2,'shared_message_width':64,'mix_initial':.38,
            'FIT_nodes_clamped':True,'FIT_query_excluded_from_every_seed_and_every_message':True,'extra_student_input_initially_zero':True,
            'auxiliary_response64':'Uncentered deterministic SVD of current FIT coefficient matrix, then standardize coordinates; identical old graph construction, decoder unchanged.'},
        'topology_adaptation':'Every globally resolved physical PPI edge, all endpoints plus every target; no top-k or target-only restriction. Uniform neighbor weights on binary union.',
        'context_initialization':'Same fitted nongraph response64 ridge applied to raw annotations at all nodes. ESM available only at2057 target nodes; other nodes explicitly sequence-missing. No new learned cache.',
        'same_biology':'Frozen common176 supplied to teacher, student base and similarity. Added student graph64 is FIT-response context, analogous to privileged response input in teacher.',
        'other_graph_priors':'GO/CORUM/GRN remain in the frozen common176. Only PPI message passing is learned in this probe.',
        'deduplication':'Deferred per user. PPI profile in common176 and response-seeded PPI messages are explicit repeated uses; no unique-entry claim.',
        'scoring':'Current aligned train=inference T0.2 family4; old asymmetric scorer is not copied.',
        'fixed':'Biological176, teacher/keys, response basis/targets/values/decoder, cluster predictor, ctrl19 and gene shift',
        'selection':'Best canonical TUNE over fixed/learned message and epochs8/16; HOLD opened only after all predictions freeze.',
        'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,'FIT_plus_TUNE_refit':False,
        'HOLD_response_truth_access_before_prediction_freeze':False,
        'FIT_exclusion_limit':'Direct response seeds are leave-one-query-out; the already frozen response-supervised biological ridge and response64 frame remain fitted to all FIT.'})
    print('FULL_SUPPORT_REFERENCE_EXACT',flush=True)


def context_family(out,catalog,active):
    """Apply existing nongraph ridge on global raw records, without new fitting."""
    ids=[g['hgnc_id'] for g in catalog];axis={ids[int(g)]:i for i,g in enumerate(active)};n=len(axis)
    target=c.load(out/'inputs/features.npz');target_rows=np.array([axis[str(h)] for h in target['hgnc_ids']])
    vocab=c.load(out/'inputs/source_vocabulary.npz');ridge=c.load(out/'identities'/MODE/'ridge.npz')
    docs=c.panel.read_json(out/'sources/raw/hgnc.json')['response']['docs'];byid={v['hgnc_id']:v for v in docs}
    accessions=defaultdict(set)
    for row in docs:
        for u in row.get('uniprot_ids',[]):accessions[u].add(row['hgnc_id'])
    accession={u:next(iter(v)) for u,v in accessions.items() if len(v)==1}
    symbols={g['symbol'].upper():g['hgnc_id'] for g in catalog}
    for g in catalog:
        for alias in g['aliases']:
            assert symbols.get(alias.upper(),g['hgnc_id'])==g['hgnc_id'];symbols[alias.upper()]=g['hgnc_id']
    family=defaultdict(set);domain=defaultdict(set);reactome=defaultdict(set)
    for h,i in axis.items():
        for v in byid[h].get('gene_group',[]):family[v].add(i)
    for path in sorted((out/'sources/global/uniprot_sources').glob('*.tsv')):
        for row in csv.DictReader(path.open(),delimiter='\t'):
            h=accession.get(row['Entry'])
            if h not in axis:continue
            for v in row['Pfam'].split(';'):
                if v.strip():domain[v.strip()].add(axis[h])
    source=t.SOURCE/'raw/NCBI2Reactome_All_Levels.txt'
    rec=next(v for v in c.panel.read_json(t.SOURCE/'source_receipts.json') if v.get('local')==str(source))
    assert c.base.sha(source)==rec['sha256'];p.link(source,out/'sources/raw/reactome.tsv')
    entrez={str(byid[h]['entrez_id']):i for h,i in axis.items() if byid[h].get('entrez_id')}
    for line in source.open():
        row=line.rstrip('\n').split('\t')
        if len(row)>=6 and row[-1]=='Homo sapiens' and row[0] in entrez:reactome[row[1]].add(entrez[row[0]])
    up=c.panel.read_json(out/'sources/global/upstream_source_manifest.json')['download_comppi_localizations_localizations/source']
    source=Path(up.get('materialized_path') or up['local']);assert c.base.sha(source)==up['identity']['sha256']
    p.link(source,out/'sources/raw/localization.tsv.gz')
    loc=np.zeros((n,6),np.float32)
    with gzip.open(source,'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['TaxID']!='9606':continue
            primary=row['Protein Name'].strip();h=accession.get(primary) or symbols.get(primary.upper())
            if h is None:
                options={accession.get(v) or symbols.get(v.upper()) for v in re.split(r'[|;,\s]+',row['Synonyms'])};options.discard(None)
                h=next(iter(options)) if len(options)==1 else None
            if h not in axis:continue
            for token in row['Major Loc With Loc Score'].split('|'):
                if ':' not in token:continue
                comp,score=token.split(':',1)
                if comp.lower() in p.a.COMPARTMENTS:
                    j=p.a.COMPARTMENTS.index(comp.lower());loc[axis[h],j]=max(loc[axis[h],j],float(score))
    pred=torch.zeros((n,64),device='cuda',dtype=torch.float64)+t.tensor(ridge['intercept']);coverage={}
    # Preserve the reference's2057-row GEMM shape for exact target parity;
    # context rows use the identical saved affine coefficients separately.
    target_pred=torch.zeros((2057,64),device='cuda',dtype=torch.float64)+t.tensor(ridge['intercept'])
    for name in p.BLOCKS[:5]:
        raw=np.zeros((n,target[name].shape[1]),np.float32)
        if name in ('family','domain','reactome'):
            memberships={'family':family,'domain':domain,'reactome':reactome}[name]
            for j,key in enumerate(vocab[name]):raw[list(memberships[str(key)]),j]=1.
        elif name=='localization':raw=loc
        else:raw[target_rows]=target[name]
        # Identical target construction is an invariant, never silently patched.
        np.testing.assert_array_equal(raw[target_rows],target[name])
        coverage[name]={'all_nonzero':int(np.any(raw!=0,axis=1).sum()),'context_nonzero':int(np.any(raw!=0,axis=1).sum()-np.any(target[name]!=0,axis=1).sum())}
        x=raw.astype(np.float64);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
        values=((x-ridge[name+'_mean'])/ridge[name+'_std']).astype(np.float32)
        pred+=t.tensor(values).double()@t.tensor(ridge[name+'_beta'])
        target_pred+=t.tensor(values[target_rows]).double()@t.tensor(ridge[name+'_beta'])
        del raw,x,values;gc.collect()
    family64=((pred.cpu().numpy()-ridge['output_mean'])/ridge['output_std']).astype(np.float32)
    family64[target_rows]=((target_pred.cpu().numpy()-ridge['output_mean'])/ridge['output_std']).astype(np.float32)
    expected=c.load(out/'identities'/MODE/'identity.npz')
    wanted=np.concatenate([expected['identity_'+v][:,:64] for v in d.SPLITS])
    np.testing.assert_array_equal(family64[target_rows],wanted)
    c.save(out/'graph/context_family.npz',family64=family64,hgnc_ids=np.array([ids[g] for g in active]),target_rows=target_rows)
    c.write(out/'graph/context_receipt.json',{'coverage':coverage,'target_raw_features_byte_equal':True,'target_family64_byte_equal':True,
        'new_fitting':False,'ESM_non_target':'Missing/zero; no claim of globally regenerated sequence features.',
        'additional_sources':[rec,up],'global_nongraph_ridge_sha256':c.base.sha(out/'identities'/MODE/'ridge.npz')})
    return family64,target_rows


def graph_support(out):
    catalog=c.panel.read_json(out/'sources/global/full_catalog.json')['genes'];n=len(catalog)
    axes=c.load(out/'inputs/features.npz');axis={g['hgnc_id']:i for i,g in enumerate(catalog)}
    targets=np.array([axis[str(h)] for h in axes['hgnc_ids']]);edges=[]
    for j in (0,1,2,3,5):
        z=c.load(out/'sources/global'/f'edges_{j}.npz');i,k=z['a'],z['b']
        valid=(i>=0)&(k>=0)&(i<n)&(k<n)&(i!=k);edges.extend([np.stack([i[valid],k[valid]]),np.stack([k[valid],i[valid]])])
    pairs=np.concatenate(edges,axis=1);adj=sp.coo_matrix((np.ones(pairs.shape[1],np.float32),(pairs[0],pairs[1])),shape=(n,n)).tocsr()
    adj.sum_duplicates();adj.data[:]=1.;active=np.union1d(np.flatnonzero(np.diff(adj.indptr)>0),targets)
    adj=adj[active][:,active];sp.save_npz(out/'graph/physical_full.npz',adj)
    family,root=context_family(out,catalog,active);degree=np.asarray(adj.sum(1)).ravel()
    # An isolated root keeps its seed; no fabricated other-gene neighbor.
    iso=degree==0;adj=adj+sp.diags(iso.astype(np.float32));degree=np.asarray(adj.sum(1)).ravel()
    transition=sp.diags(1/degree)@adj;transition=transition.tocsr();sp.save_npz(out/'graph/transition.npz',transition)
    c.write(out/'graph/support.json',{'nodes':len(active),'target_nodes':len(root),'context_nodes':len(active)-len(root),
        'directed_physical_edges':int(adj.nnz-iso.sum()),'target_isolates':int(iso[root].sum()),'all_globally_resolved_physical_edges_retained':True,
        'top_k_pruning':False,'two_step_operator':True,'physical_sha256':c.base.sha(out/'graph/physical_full.npz')})
    return family,root,transition


def csr_tensor(matrix):
    return torch.sparse_csr_tensor(torch.as_tensor(matrix.indptr,dtype=torch.int64,device='cuda'),
        torch.as_tensor(matrix.indices,dtype=torch.int64,device='cuda'),t.tensor(matrix.data.astype(np.float32)),size=matrix.shape)


def build(args):
    d.b.guard();family,roots,transition=graph_support(args.out);n=len(family);nf=p.NF
    fit=t.tensor(family[roots[:nf]]);mean=fit.mean(0);std=fit.std(0,unbiased=False).clamp_min(1e-6)
    normalized=F.normalize((t.tensor(family)-mean)/std,dim=1)
    vals,indices=torch.topk(normalized@normalized[t.tensor(roots[:nf])].T,17,dim=1)
    response=c.load(args.out/'fixed/response_targets.npz')['rebuilt_fit'].astype(np.float32)
    _,_,vh=np.linalg.svd(response.astype(np.float64),full_matrices=False);basis=vh[:64].T.astype(np.float32)
    coords=response@basis;cm=coords.mean(0,keepdims=True);cs=np.maximum(coords.std(0,keepdims=True),1e-6)
    values=t.tensor((coords-cm)/cs)
    c.save(args.out/'graph/response_projection.npz',basis=basis,mean=cm,std=cs)
    fit_index=torch.full((n,),-1,dtype=torch.long,device='cuda');fit_index[t.tensor(roots[:nf])]=torch.arange(nf,device='cuda')
    P=csr_tensor(transition);proots=csr_tensor(transition[roots]);all_stats=[];audit=[]
    for start in range(0,len(roots),16):
        q=torch.arange(start,min(start+16,len(roots)),device='cuda');nq=len(q)
        # One query-specific global seed state. Every instance of FIT q is hidden.
        logits=vals[None].expand(nq,-1,-1).clone();donors=indices[None].expand(nq,-1,-1)
        exclude=torch.where(q<nf,q,-1)[:,None,None];logits.masked_fill_(donors==exclude,-torch.inf)
        v,j=logits.topk(16,dim=2);selected=donors.gather(2,j)
        assert not torch.any(selected==exclude)
        seed=(F.softmax(v/.18,dim=2)[...,None]*values[selected]).sum(2)
        observed=(fit_index[None]>=0)&(fit_index[None]!=exclude[:,:,0])
        seed=torch.where(observed[:,:,None],values[fit_index.clamp_min(0)][None],seed)
        assert not observed[torch.arange(nq,device='cuda'),t.tensor(roots)[q]].any()
        flat=seed.permute(1,0,2).reshape(n,-1)
        first=torch.sparse.mm(P,flat).reshape(n,nq,64).permute(1,0,2)
        residual=(first-seed)*(~observed)[:,:,None]
        # These sufficient statistics exactly factor the shared linear two-hop
        # residual operator, including observed-node clamping.
        second=torch.sparse.mm(proots,residual.permute(1,0,2).reshape(n,-1)).reshape(len(roots),nq,64)
        qi=torch.arange(nq,device='cuda');root=t.tensor(roots)[q]
        stats=torch.cat((seed[qi,root],first[qi,root],second[q,qi]),1)
        if start in (0,1424):
            W=torch.eye(64,device='cuda')*.9+torch.arange(64,device='cuda')[:,None]*.0001;a=.38
            child=seed+a*F.linear(first-seed,W)*(~observed)[:,:,None]
            msg=torch.sparse.mm(proots,child.permute(1,0,2).reshape(n,-1)).reshape(len(roots),nq,64)[q,qi]
            literal=seed[qi,root]+a*F.linear(msg-seed[qi,root],W)
            sr,sb,sc=stats.chunk(3,1);factored=sr+a*F.linear(sb-sr,W)+a*a*F.linear(F.linear(sc,W),W)
            error=float((literal-factored).abs().max());assert error<2e-5,error
            audit.append({'query_start':start,'literal_two_hop_max_error':error})
        all_stats.append(stats.cpu().numpy())
        if start%256==0:print('GRAPH_SEEDS_BUILT',start,'/',len(roots),flush=True)
        del seed,flat,first,residual,second,selected,logits;gc.collect()
    stats=np.concatenate(all_stats);c.save(args.out/'graph/sufficient_statistics.npz',**{'stats_'+k:stats[sl] for k,sl in d.SPLITS.items()})
    c.save(args.out/'graph/knn.npz',indices=indices.cpu().numpy(),logits=vals.cpu().numpy(),response64=values.cpu().numpy(),roots=roots)
    c.write(args.out/'graph/seed_audit.json',{'FIT_query_direct_response_excluded_all_nodes':True,'TUNE_HOLD_observed_responses_used':False,
        'literal_operator_checks':audit,'statistics_sha256':c.base.sha(args.out/'graph/sufficient_statistics.npz')})
    print('FULL_SUPPORT_GRAPH_READY',c.panel.read_json(args.out/'graph/support.json'),flush=True)


class GraphStudent(nn.Module):
    def __init__(self,seed,data,learned=True):
        super().__init__();self.student=b.initialize(seed,data)
        old=self.student.body[0]
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed+71);new=nn.Linear(240,old.out_features).cuda()
        with torch.no_grad():new.weight.zero_();new.weight[:,:176].copy_(old.weight);new.bias.copy_(old.bias)
        self.student.body[0]=new
        self.msg=nn.Linear(64,64,bias=False).cuda();nn.init.eye_(self.msg.weight)
        self.alpha_logit=nn.Parameter(torch.tensor(math.log(.38/.62),device='cuda'))
        self.msg.requires_grad_(learned);self.alpha_logit.requires_grad_(learned)
    def forward(self,x):
        base=x[:,:176];root,first,second=x[:,176:].chunk(3,1);a=torch.sigmoid(self.alpha_logit)
        state=root+a*self.msg(first-root)+a*a*self.msg(self.msg(second))
        return self.student(torch.cat((base,state),1))


def data_for(out):
    data=b.data_for(out,MODE);z=c.load(out/'graph/sufficient_statistics.npz')
    data['student_features']={k:torch.cat((v,t.tensor(z['stats_'+k])),1) for k,v in data['legacy'].items()}
    for name in ('sufficient_statistics.npz','context_family.npz','physical_full.npz','knn.npz','response_projection.npz'):
        data['hashes']['graph/'+name]=c.base.sha(out/'graph'/name)
    return data


def train(args):
    d.b.guard();data=data_for(args.out);truth={v:c.load(R/'labels'/(v+'.npz'))['gene_delta'] for v in ('fit','tune')};rows=[]
    for mode in ARMS:
        model=GraphStudent(123460,data,mode=='learned_message')
        optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=c.base.LR,weight_decay=c.base.WD,fused=True)
        generator=torch.Generator(device='cuda').manual_seed(123489);history=[];s.SPECS[mode]={}
        for epoch in range(1,17):
            model.train();order=torch.randperm(p.NF,generator=generator,device='cuda')
            for start in range(0,p.NF,c.base.BATCH):
                loss=c.a.learning.terms(model,data,'fit',{},order[start:start+c.base.BATCH])[0];assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.base.GRAD_CLIP,error_if_nonfinite=True);optimizer.step()
            model.eval()
            with torch.no_grad():history.append({'epoch':epoch,**{v:c.pop.numeric_terms(c.a.learning.terms(model,data,v,{})) for v in ('fit','tune')}})
            if epoch in CHECKPOINTS:
                row=s.record(args,model,data,mode,123460,truth,history,epoch=epoch,name=f'{mode}_e{epoch}_s123460')
                row.update(identity_mode=MODE,changed_components=['auxiliary_full_support_response_graph64','student_retraining'],
                    graph_message_learned=mode=='learned_message',biological_identity_unchanged=True,teacher_unchanged=True,
                    graph_input_width=64,student_input_width=240,statistics_storage_width=368,
                    graph_mix=float(torch.sigmoid(model.alpha_logit)),message_drift=float(torch.linalg.norm(model.msg.weight-torch.eye(64,device='cuda'))),
                    teacher_checkpoint_sha256=data['hashes']['teacher'])
                rows.append(row);c.write(args.out/'tune_records.json',rows)
        del model,optimizer;gc.collect();torch.cuda.empty_cache()
    p.freeze(args.out,rows)


def evaluate(args):p.evaluate(args)


def verify(args):
    d.b.guard();data=data_for(args.out)
    for row in c.panel.read_json(args.out/'results.json'):
        folder=args.out/'arms'/row['arm'];assert c.base.sha(folder/'model.pt')==row['checkpoint_sha256']
        for name,expected in row['input_artifact_hashes'].items():assert data['hashes'][name]==expected
        model=GraphStudent(row['seed'],data,row['graph_message_learned']);model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=c.pop.predict(model,data)
        for split in d.SPLITS:
            for k,v in c.load(folder/(split+'.npz')).items():np.testing.assert_array_equal(v,actual[split][k])
    c.write(args.out/'runner_verification.json',{'maximum_absolute_error':0.,'verified':True,
        'scope':'Fresh process: hashed response-graph statistics + biological176 + teacher keys -> learned graph/student -> all recorded FIT/TUNE/HOLD predictions.',
        'graph_construction_checks':'Raw target feature and Family64 parity; full physical edge support; explicit FIT self exclusion; literal two-hop/factored operator comparison.',
        'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})
    print('FULL_SUPPORT_GRAPH_REPLAY_EXACT',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','build','train','evaluate','verify'));parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();c.base.seed_all(123460);globals()[args.phase](args)
if __name__=='__main__':main()
