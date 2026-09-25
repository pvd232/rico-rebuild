"""Resumable first-class model sweep with mandatory HOLD reporting.

Selection uses TUNE only. A partial shard is never a whole-campaign model freeze.
Large NEW outputs may be evicted only after immutable cloud verification.
"""
from __future__ import annotations
import argparse,gc,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from rico.experiments import asymmetric_family64_oof as base
from rico.experiments import asymmetric_ppi_soft_bias as old
from rico.experiments import regulatory_upgrade_data as data_module
from rico.domain.regulatory_upgrade_model import Config,UpgradeModel,response_loss,row_correlation

BUCKET='mantra-mlfg-prod-uscentral1-8e7a'


def configs(group='core',ag='off'):
    result=[]
    for rep in ('linear','mlp','regulatory','heterogeneous'):
        for head in ('retrieval','empirical','signed'):
            for hp in ('a','b'):
                result.append(Config(representation=rep,head=head,alphagenome=ag,
                    learning_rate=.0003 if hp=='a' else .001,weight_decay=.001 if hp=='a' else .01,
                    dropout=.1 if hp=='a' else .2,replicate=hp))
    if group=='core':return result
    result=[]
    for hp in ('a','b'):
        common=dict(representation='heterogeneous',alphagenome=ag,replicate=hp,
                    learning_rate=.0003 if hp=='a' else .001,weight_decay=.001 if hp=='a' else .01,
                    dropout=.1 if hp=='a' else .2)
        result.append(Config(head='mixture',**common))
        result.append(Config(head='signed',recurrent=True,**common))
        for mode in ('free','soft','shuffle'):result.append(Config(head='signed',sign_mode=mode,**common))
        result.append(Config(head='signed',relation_mode='reverse',**common))
        result.append(Config(head='signed',relation_mode='unsigned',**common))
        for mode in ('gumbel','rl'):
            for budget in (8,16):result.append(Config(head='mixture',selector=mode,budget=budget,**common))
    return result


def code_refs():
    from rico.domain import regulatory_upgrade_model
    from rico.experiments import regulatory_upgrade_complexes
    from rico.experiments import regulatory_upgrade_alphagenome_exact
    modules=(sys.modules[__name__],data_module,regulatory_upgrade_model,regulatory_upgrade_complexes,regulatory_upgrade_alphagenome_exact,base,old)
    return {str(Path(m.__file__)):base.sha(Path(m.__file__)) for m in modules}


def publish(folder:Path,prefix:str):
    from viper._cloud import ViperCloudDestination,manifest_revision
    from viper.gcs import GcsProvider
    from viper.references import SnapshotFileRef
    provider=GcsProvider(folder,BUCKET);files=[];sources={}
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or p.name.endswith(('.tmp','.log')) or p.name=='cloud_snapshot.ref.json':continue
        ident=SnapshotFileRef(path=prefix+'/'+p.relative_to(folder).as_posix(),sha256=base.sha(p),bytes=p.stat().st_size)
        files.append(ident);sources[ident.path]=p
    snapshot=provider.publish_revision(destination=ViperCloudDestination(owner='pvd232',workspace='rico_rebuild'),
        revision=manifest_revision(tuple(files)),sources=sources,files=tuple(files))
    for item in files:provider.verify_file(provider.file_ref(snapshot,item.path),item)
    ref={'snapshot':snapshot.model_dump(mode='json'),'files':[x.model_dump(mode='json') for x in files],
         'all_cloud_files_verified':True,'native_viper_stage_execution':False}
    base.save_json(folder/'cloud_snapshot.ref.json',ref)
    return ref


def prepare(data_path):
    from rico.experiments import regulatory_upgrade_complexes
    data_module.complex_graph=regulatory_upgrade_complexes.build
    data_module.prepare(data_path)
    base.save_json(data_path/'recipe_binding.json',{'CORUM_builder':'regulatory_upgrade_complexes.build',
        'reason':'pinned CORUM bytes are BioPAX gzip, not tabular CORUM','code':code_refs()})
    dest=data_path/'implementation';dest.mkdir(exist_ok=True)
    for name in code_refs():shutil.copy2(name,dest/Path(name).name)
    shutil.copy2(data_module.PLAN,data_path/'selection_contract.v1.json')
    if not (data_path/'cloud_snapshot.ref.json').exists():
        ref=publish(data_path,f'experiments/regulatory_final_sweep/{os.environ.get("GITHUB_RUN_ID","manual")}/prepared')
        base.log('UPGRADE_DATA_PINNED',{'snapshot':ref['snapshot'],'files':len(ref['files'])})


def model_for(cfg,pack):
    return UpgradeModel(cfg,[x.shape[1] for x in pack['blocks']],pack['relation_names'],
        len(pack['regulator_ids']),pack['edge_tf'],pack['edge_gene'],pack['edge_sign'],len(pack['gene_ids'])).cuda()


def transformed_pack(pack,cfg):
    d=dict(pack)
    if cfg.sign_mode=='shuffle':
        ix=np.random.default_rng(81173).permutation(len(d['edge_sign']))
        d['edge_sign']=d['edge_sign'][torch.as_tensor(ix,device='cuda')]
    if cfg.relation_mode in ('reverse','unsigned'):
        operators=list(d['operators']);induced=list(d.get('induced',[]));names=d['relation_names']
        if cfg.relation_mode=='reverse':
            for i,name in enumerate(names):
                if name.startswith('reg_'):
                    other=name.replace('_forward','_TEMP').replace('_reverse','_forward').replace('_TEMP','_reverse')
                    j=names.index(other);operators[i]=d['operators'][j]
                    if induced:induced[i]=d['induced'][j]
        else:
            for direction in ('forward','reverse'):
                indices=[i for i,name in enumerate(names) if name.startswith('reg_') and name.endswith(direction)]
                merged=sum((d['operators'][i] for i in indices[1:]),d['operators'][indices[0]]).coalesce()
                for i in indices:operators[i]=merged/len(indices)
                if induced:
                    a=sum(d['induced'][i] for i in indices)/len(indices)
                    for i in indices:induced[i]=a
        d['operators']=operators;d['induced']=induced
    return d


def predict(model,pack,split,rows=None,selector_mode=None):
    if rows is None:rows=pack['rows'][split]
    control=pack['controls']['fit'][pack['fit_lookup'][rows]] if split=='fit' else pack['controls'][split]
    kw={}
    if model.cfg.head in ('retrieval','mixture'):
        kw=dict(bank_rows=pack['rows']['fit'],bank_values=pack['fit_values'],bank_response=pack['fit_response'])
    return model(pack,rows,control,selector_mode=selector_mode,**kw)


def metrics(pred,truth,tf_mask):
    a=pred.astype(np.float64);b=truth.astype(np.float64);corr=old.corr64(a,b)
    ac=a-a.mean(1,keepdims=True);bc=b-b.mean(1,keepdims=True)
    ac/=np.maximum(np.linalg.norm(ac,axis=1,keepdims=True),1e-12)
    bc/=np.maximum(np.linalg.norm(bc,axis=1,keepdims=True),1e-12)
    cross=ac@bc.T;correct=np.diag(cross)
    discrimination=((cross<=correct[:,None]).sum(1)-1)/max(len(a)-1,1)
    norms=np.linalg.norm(a,axis=1)/np.maximum(np.linalg.norm(b,axis=1),1e-12)
    return {'pearson_delta':float(corr.mean()),'mse':float(np.mean((a-b)**2)),
            'perturbation_discrimination':float(discrimination.mean()),'median_amplitude_ratio':float(np.median(norms)),
            'tf_count':int(tf_mask.sum()),'tf_pearson_delta':float(corr[tf_mask].mean()) if tf_mask.any() else None,
            'non_tf_pearson_delta':float(corr[~tf_mask].mean()) if (~tf_mask).any() else None},corr


def train_one(pack,cfg,seed,folder):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    base.configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    torch.use_deterministic_algorithms(True,warn_only=True);old.precise()
    d=transformed_pack(pack,cfg);model=model_for(cfg,d)
    parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    optim=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=cfg.updates,eta_min=cfg.learning_rate*.05)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats();best=-float('inf');best_step=0;history=[];best_state=None
    batch_size=128 if cfg.selector!='none' else 256
    base.save_json(folder/'config.json',{'model':cfg.record(),'seed':seed,'parameters':parameters,'batch_size':batch_size,
        'state':'training','commit':os.environ.get('GITHUB_SHA'),'code':code_refs(),'HOLD_opened':False})
    for step in range(1,cfg.updates+1):
        model.train();optim.zero_grad(set_to_none=True)
        ix=torch.randperm(len(d['rows']['fit']),device='cuda')[:batch_size];rows=d['rows']['fit'][ix]
        selector_mode='gumbel' if cfg.selector!='none' and step<=cfg.warmup_updates else None
        pred,aux=predict(model,d,'fit',rows,selector_mode)
        per=response_loss(pred,d['fit_values'][ix],d['output_scale'],cfg.mse_weight);loss=per.mean()
        if cfg.head=='mixture':
            independent=sum(response_loss(v,d['fit_values'][ix],d['output_scale'],cfg.mse_weight).mean() for v in aux['experts'].values())/3
            loss=independent if step<=cfg.warmup_updates else loss+.1*independent
        if cfg.sign_mode=='soft':loss=loss+.01*aux['sign_penalty']
        if cfg.selector=='rl' and step>cfg.warmup_updates:
            model.eval()
            with torch.no_grad():
                greedy,_=predict(model,d,'fit',rows,'greedy')
                baseline=response_loss(greedy,d['fit_values'][ix],d['output_scale'],cfg.mse_weight)
            model.train()
            loss=loss+((per-baseline).detach()*aux['log_probability']).mean()-.001*aux['selector_entropy'].mean()
        if not torch.isfinite(loss):raise RuntimeError('nonfinite training objective')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(grad):raise RuntimeError('nonfinite gradient')
        optim.step();scheduler.step()
        if step==1 or step%cfg.evaluation_every==0:
            model.eval()
            with torch.no_grad():
                tune,_=predict(model,d,'tune');score=float(row_correlation(tune+d['tune_shift'],d['tune_truth']).mean())
            row={'step':step,'training_loss':float(loss.detach()),'tune_pd':score,'seconds':time.monotonic()-start}
            history.append(row);base.log('UPGRADE_LEARNING',{'name':cfg.name,'seed':seed,**row})
            if score>best+1e-8:
                best=score;best_step=step;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                torch.save({'config':cfg.record(),'state_dict':best_state,'step':step,'tune_pd':best,'seed':seed},folder/'checkpoint.pt')
            if step>=200 and step-best_step>=cfg.patience:break
    if best_state is None:raise RuntimeError('no valid TUNE-selected checkpoint')
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():
        tune,taux=predict(model,d,'tune');hold,haux=predict(model,d,'hold')
        tp=(tune+d['tune_shift']).cpu().numpy();hp=(hold+d['hold_shift']).cpu().numpy()
        identities=torch.cat([model.encode(d,d['rows'][s],'greedy' if model.selector else None)[0] for s in ('fit','tune','hold')]).cpu().numpy()
    np.savez_compressed(folder/'predictions.npz',tune=tp,hold=hp,perts_tune=d['axes']['tune'],perts_hold=d['axes']['hold'],response_gene_ids=d['gene_ids'])
    np.savez_compressed(folder/'identities.npz',identities=identities,ids=np.concatenate([d['ids'][d['rows'][s].cpu().numpy()] for s in ('fit','tune','hold')]))
    base.save_json(folder/'freeze.json',{'checkpoint_sha256':base.sha(folder/'checkpoint.pt'),
        'prediction_sha256':base.sha(folder/'predictions.npz'),'tune_selection_only':True,'HOLD_truth_opened':False})
    data=base.load_inputs();hi=old.load_hold_inputs(data);truth=old.truth_hold(data,hi)
    tf=(d['root_regulator'][d['rows']['hold']]>=0).cpu().numpy()
    hold_metrics,scores=metrics(hp,truth,tf)
    tune_metrics,ts=metrics(tp,data['truth'],(d['root_regulator'][d['rows']['tune']]>=0).cpu().numpy())
    if abs(tune_metrics['pearson_delta']-best)>2e-6:raise RuntimeError('selected TUNE score did not replay')
    np.savez_compressed(folder/'scores.npz',hold=scores,tune=ts)
    result={'name':cfg.name,'config':cfg.record(),'seed':seed,'parameters':parameters,'selected_update':best_step,
        'trained_updates':step,'selected_after_selector_warmup':best_step>cfg.warmup_updates if cfg.selector!='none' else None,
        'tune':tune_metrics,'hold':hold_metrics,'history':history,'seconds':time.monotonic()-start,
        'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
        'prediction_sha256':base.sha(folder/'predictions.npz'),'checkpoint_sha256':base.sha(folder/'checkpoint.pt'),
        'native_viper_stage_execution':False,'accepted_model_modified':False,'whole_campaign_complete':False}
    if cfg.head=='mixture':
        result['hold_mean_expert_weights']=haux['expert_weights'].mean(0).cpu().tolist()
        for name,v in haux['experts'].items():
            result.setdefault('hold_experts',{})[name]=float(old.corr64((v+d['hold_shift']).cpu().numpy(),truth).mean())
    base.save_json(folder/'result.json',result);base.log('UPGRADE_HOLD',{k:v for k,v in result.items() if k not in ('history','config')})
    del model,d,optim,scheduler,aux,haux,taux;gc.collect();torch.cuda.empty_cache()
    return result


def baseline(out,seed):
    folder=out/f'baseline_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    data=base.load_inputs();hold=old.load_hold_inputs(data);d=old.make_tensors(data,hold,{})
    checkpoint=data_module.PARENT/str(seed)/'historical.pt'
    record=torch.load(checkpoint,map_location='cpu',weights_only=False)
    # Exact parent load_model ordering: input tensors use highest precision;
    # historical encoder/scoring then enables the recorded fast-CUDA profile.
    base.configure_reproducible_torch(seed,torch.device('cuda'),fast_cuda=True)
    model=base.HopfieldEncoder(192,384,128).cuda();model.load_state_dict(record['state_dict']);model.eval()
    with torch.no_grad():
        tp=old.predict(model,d,'tune',record['policy'],0.,False).cpu().numpy()
        hp=old.predict(model,d,'hold',record['policy'],0.,False).cpu().numpy()
    with np.load(data_module.PARENT/str(seed)/'historical_prediction.npz') as z:np.testing.assert_array_equal(hp,z['prediction'])
    truth=old.truth_hold(data,hold)
    result={'name':'historical','seed':seed,'tune':{'pearson_delta':float(old.corr64(tp,data['truth']).mean())},
            'hold':{'pearson_delta':float(old.corr64(hp,truth).mean())},'exact_parent_prediction_replay':True,
            'parent_checkpoint_sha256':base.sha(checkpoint)}
    base.save_json(folder/'result.json',result);base.log('UPGRADE_BASELINE',result)
    del model,d;torch.cuda.empty_cache()


def load_data(data_path,induced,alphagenome='off'):
    receipt=json.loads((data_path/'prepared_receipt.json').read_text())
    if base.sha(data_path/'prepared.pt')!=receipt['prepared_sha256']:raise ValueError('prepared input checksum changed')
    p=data_module.load_pack(data_path,need_induced=induced)
    if alphagenome!='off':
        from rico.experiments.regulatory_upgrade_alphagenome_exact import attach
        p=attach(p,alphagenome,data_path)
    lookup=torch.full((len(p['ids']),),-1,dtype=torch.long,device='cuda')
    lookup[p['rows']['fit']]=torch.arange(len(p['rows']['fit']),device='cuda');p['fit_lookup']=lookup
    return p


def verify(data_path,folder):
    old.precise();torch.set_num_threads(4);torch.use_deterministic_algorithms(True,warn_only=True)
    result=json.loads((folder/'result.json').read_text());freeze=json.loads((folder/'freeze.json').read_text())
    if base.sha(folder/'checkpoint.pt')!=freeze['checkpoint_sha256'] or base.sha(folder/'predictions.npz')!=freeze['prediction_sha256']:
        raise ValueError('frozen output checksum changed')
    cfg=Config(**result['config']);p=transformed_pack(load_data(data_path,cfg.selector!='none',cfg.alphagenome),cfg)
    model=model_for(cfg,p);record=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(record['state_dict']);model.eval();errors={}
    with np.load(folder/'predictions.npz') as z:
        with torch.no_grad():
            for split in ('tune','hold'):
                pred,_=predict(model,p,split);actual=(pred+p[split+'_shift']).cpu().numpy()
                np.testing.assert_allclose(actual,z[split],atol=2e-6,rtol=2e-5)
                errors[split]=float(np.max(np.abs(actual-z[split])))
        saved_hold=z['hold'].copy()
    source_data=base.load_inputs();hi=old.load_hold_inputs(source_data)
    score=float(old.corr64(saved_hold,old.truth_hold(source_data,hi)).mean())
    if abs(score-result['hold']['pearson_delta'])>1e-10:raise ValueError('independent metric verification failed')
    receipt={'fresh_process':True,'checkpoint_replayed':True,'prediction_errors':errors,
             'numpy_float64_hold_pd':score,'code':code_refs(),'result_sha256':base.sha(folder/'result.json')}
    base.save_json(folder/'independent_verification.json',receipt);base.log('UPGRADE_VERIFIED',receipt)


def run(out,data_path,seed,group,ag):
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);suite=configs(group,ag)
    resolved={'configs':[c.record() for c in suite],'seed':seed,'code':code_refs(),
        'selection_contract_sha256':base.sha(data_module.PLAN),'data_receipt':json.loads((data_path/'prepared_receipt.json').read_text()),
        'data_snapshot':json.loads((data_path/'cloud_snapshot.ref.json').read_text())['snapshot'],
        'full_campaign_freeze_allowed':False,'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA')}
    base.save_json(out/'resolved_sweep.json',resolved)
    if ag!='off':
        from rico.experiments import regulatory_upgrade_alphagenome_exact as ag_source
        bundle=Path(os.environ['RICO_ALPHAGENOME_BUNDLE']);ag_source.check(bundle,data_path)
        resolved['alphagenome_bundle']=json.loads((bundle/'bundle.json').read_text())
        resolved['alphagenome_snapshot']=json.loads((bundle/'cloud_snapshot.ref.json').read_text())['snapshot']
        base.save_json(out/'resolved_sweep.json',resolved)
    baseline(out,seed);p=load_data(data_path,group!='core',ag);records=[]
    for cfg in suite:
        folder=out/cfg.name;folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'cloud_snapshot.ref.json').exists():base.save_json(folder/'source_context.ref.json',resolved)
        result=train_one(p,cfg,seed,folder)
        if not (folder/'cloud_snapshot.ref.json').exists():
            subprocess.run([sys.executable,'-u','-m','rico.experiments.regulatory_upgrade_campaign',
                            '--phase','verify','--data',str(data_path),'--output',str(folder)],check=True)
            ref=publish(folder,f'experiments/regulatory_final_sweep/{os.environ.get("GITHUB_RUN_ID","manual")}/{seed}/{cfg.name}')
            base.log('UPGRADE_PINNED',{'name':cfg.name,'seed':seed,'snapshot':ref['snapshot']})
        records.append({'name':cfg.name,'tune':result['tune'],'hold':result['hold'],'seed':seed})
        base.save_json(out/'completed.json',{'completed':len(records),'planned':len(suite),'records':records,'full_campaign_freeze_allowed':False})
        for name in ('checkpoint.pt','predictions.npz','identities.npz','scores.npz'):
            path=folder/name
            if path.exists():path.unlink()
    base.log('UPGRADE_SHARD_COMPLETE',{'seed':seed,'group':group,'alphagenome':ag,'fits':len(records),'HOLD_scored':len(records),'full_campaign_freeze_allowed':False})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('prepare','train','verify'),default='train')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--data',type=Path)
    ap.add_argument('--seed',type=int,choices=data_module.SEEDS,default=123457);ap.add_argument('--group',choices=('core','extensions'),default='core')
    ap.add_argument('--alphagenome',choices=('off','matched_off','tf','multimodal'),default='off');args=ap.parse_args()
    if args.phase=='prepare':prepare(args.output)
    elif args.phase=='verify':verify(args.data,args.output)
    else:run(args.output,args.data,args.seed,args.group,args.alphagenome)

if __name__=='__main__':main()
