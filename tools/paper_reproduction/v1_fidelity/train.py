"""Train a version-explicit AdaPert candidate to an epoch/validation stopping rule.

There is no per-model elapsed-time truncation. Saved optimizer, scheduler and RNG
states support true resumption. Primary selection follows v1 Eq.22's shared
observed global control; the previous batch-matched score remains separately
reported. Exact author evaluation inputs and missing hyperparameters are not
claimed to have been recovered.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from tools.paper_reproduction.v1_fidelity.data import prepare, save_json, sha
from tools.paper_reproduction.v1_fidelity.model import AdaPertV1, ModelConfig
from tools.paper_reproduction.train_campaign import evaluate, seed_all

PRIMARY = 'global_control_gene_PD'


def atomic_torch_save(path, obj):
    """Replace one complete checkpoint atomically without exposing partial bytes."""
    temporary = path.with_suffix('.tmp')
    torch.save(obj, temporary)
    temporary.replace(path)


def checkpoint(model, optimizer, scheduler, epoch, history, best, selected,
               stale, config, provenance):
    """Capture every state needed to resume at the next complete epoch."""
    return {'model':model.state_dict(),'optimizer':optimizer.state_dict(),
        'scheduler':scheduler.state_dict(),'epoch':epoch,'history':history,
        'best':best,'selected':selected,'stale':stale,'config':config,
        'provenance':provenance,'python_rng':random.getstate(),
        'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all()}


def main():
    """Execute one declared interpretation, not a hidden hyperparameter search."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--encoder',choices=('equation6_mean','v2_gat_control'),default='equation6_mean')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--patience',type=int,default=20)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--learning-rate',type=float,default=.0005)
    args=parser.parse_args()
    if args.epochs<1 or args.patience<1:
        raise ValueError('Positive epoch and validation patience limits required')
    if not torch.cuda.is_available():
        raise RuntimeError('Use the authorized L4')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'result.json').exists():
        print('ALREADY_COMPLETED',args.out,flush=True)
        return
    seed_all(args.seed)
    data=prepare(args.root,args.out)
    model_config=ModelConfig(encoder=args.encoder)
    config={'model':model_config.as_dict(),'seed':args.seed,'maximum_epochs':args.epochs,
        'early_stopping_patience':args.patience,'minimum_improvement':1e-5,
        'batch_size':64,'drop_last':True,'learning_rate':args.learning_rate,
        'weight_decay':.0001,'optimizer':'AdamW',
        'scheduler':{'name':'ReduceLROnPlateau','mode':'max','factor':.5,'patience':5,
                     'threshold':1e-5,'threshold_mode':'abs','min_lr':1e-6},
        'primary_selection_metric':PRIMARY,'surface':data['metadata']['surface'],
        'training_settings_status':'Declared choices from v1 Table 8 baseline search space, NOT a recovered AdaPert recipe',
        'inference_selector':'deterministic noise-free threshold; not specified in attached v1',
        'test_used_for_selection':False,'RICO_target_eligible':False,
        'production_promotion':False,'wall_clock_training_cutoff':None}
    source_files=[Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('data.py'),
                  Path('tools/paper_reproduction/train_campaign.py'),Path('tools/paper_reproduction/native_data.py')]
    provenance={'source_sha256':{str(f):sha(f) for f in source_files},
        'github_sha':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
        'python':os.sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
        'GPU':torch.cuda.get_device_name(0),'input_builder_schema':data['metadata']['schema'],
        'input_source_sha256':data['metadata']['source_sha256'],
        'GenePT_sha256':data['metadata']['semantics']['archive_sha256']}
    model=AdaPertV1(data['edge'].cuda(),data['metadata']['graph_nodes'],data['semantics'].cuda(),
                   len(data['metadata']['genes']),model_config).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,**{k:v for k,v in config['scheduler'].items() if k!='name'})
    train=data['datasets']['train']
    x,ids=train['x'].cuda(),train['node'].cuda()
    ci,controls=train['control_index'].cuda(),train['controls'].cuda()
    deg=data['deg'].cuda()
    history=[]; best=-float('inf'); start_epoch=0; selected=0; stale=0
    if (args.out/'last.pt').exists():
        saved=torch.load(args.out/'last.pt',map_location='cuda',weights_only=False)
        if saved['config']!=config or saved['provenance']['source_sha256']!=provenance['source_sha256']:
            raise ValueError('Refuse silent resume with altered model, objective or source')
        if saved['provenance']['input_source_sha256']!=provenance['input_source_sha256'] or saved['provenance']['GenePT_sha256']!=provenance['GenePT_sha256']:
            raise ValueError('Resume input sources changed')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        start_epoch,best,selected,stale,history=(saved[k] for k in ('epoch','best','selected','stale','history'))
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([r.cpu() for r in saved['cuda_rng']])
        print('RESUMED_EPOCH',start_epoch,flush=True)
    save_json(args.out/'config.json',config)
    save_json(args.out/'provenance.json',provenance)
    start=time.monotonic()
    print('V1_TRAIN_STARTED',args.encoder,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    status='maximum_epochs'
    for epoch in range(start_epoch+1,args.epochs+1):
        if stale>=args.patience:
            status='validation_early_stop'; break
        model.train(); order=torch.randperm(len(x),device='cuda')
        totals={}; batches=0; epoch_start=time.monotonic()
        for begin in range(0,len(x)-63,64):
            rows=order[begin:begin+64]; basal=controls[ci[rows]]
            prediction,extra=model(basal,ids[rows])
            loss,terms=model.loss(prediction,x[rows],basal,deg[ids[rows]],extra,data['huber_delta'])
            if not bool(torch.isfinite(loss)):
                save_json(args.out/'failure.json',{'epoch':epoch,'batch':batches,'reason':'Nonfinite objective'})
                raise RuntimeError('Nonfinite objective')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if batches==0:
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                    raise RuntimeError('Nonfinite gradient at epoch boundary')
                if epoch==1:
                    gradients={n:float(p.grad.norm()) if p.grad is not None else None for n,p in model.named_parameters()}
                    save_json(args.out/'initial_gradients.json',gradients)
                    if not any(v and v>0 for n,v in gradients.items() if n.startswith('score_')):
                        raise RuntimeError('Declared threshold surrogate does not reach scorer')
            optimizer.step()
            for name,value in terms.items():
                totals[name]=totals.get(name,0.)+float(value.detach())
            batches+=1
            if batches==1 or batches%250==0:
                progress={'state':'training','encoder':args.encoder,'epoch':epoch,'batch':batches,
                    'batches_per_epoch':len(x)//64,'objective':float(loss.detach()),
                    'learning_rate':optimizer.param_groups[0]['lr'],'seconds':time.monotonic()-start}
                save_json(args.out/'progress.json',progress)
                print('V1_PROGRESS',json.dumps(progress),flush=True)
        validation,_=evaluate(model,'adapert',data['datasets']['val'],data['global_control'],len(data['names'])-1)
        score=validation[PRIMARY]
        improved=score>best+config['minimum_improvement']
        if improved:
            best,selected,stale=score,epoch,0
            atomic_torch_save(args.out/'best.pt',{'model':model.state_dict(),'epoch':epoch,
                'validation':validation,'config':config,'provenance':provenance})
        else:
            stale+=1
        scheduler.step(score)
        row={'epoch':epoch,'losses':{k:v/batches for k,v in totals.items()},'validation':validation,
            'best_primary_validation_PD':best,'selected_epoch':selected,'stale_epochs':stale,
            'next_learning_rate':optimizer.param_groups[0]['lr'],
            'epoch_seconds':time.monotonic()-epoch_start,'elapsed_seconds':time.monotonic()-start}
        history.append(row)
        atomic_torch_save(args.out/'last.pt',checkpoint(model,optimizer,scheduler,epoch,history,best,selected,stale,config,provenance))
        save_json(args.out/'history.json',{'history':history})
        print('V1_EPOCH',json.dumps(row),flush=True)
        if stale>=args.patience:
            status='validation_early_stop'; break
    best_state=torch.load(args.out/'best.pt',map_location='cuda',weights_only=False)
    selection={'selected_epoch':best_state['epoch'],'validation':best_state['validation'],
        'primary':PRIMARY,'test_used_for_selection':False,'stopping_reason':status,
        'completed_epochs':history[-1]['epoch']}
    save_json(args.out/'selection.json',selection)
    model.load_state_dict(best_state['model']); model.eval()
    # Fresh model reload is checked at the selected state before final test access.
    again=AdaPertV1(data['edge'].cuda(),data['metadata']['graph_nodes'],data['semantics'].cuda(),
                   len(data['metadata']['genes']),model_config).cuda()
    again.load_state_dict(best_state['model']); again.eval()
    with torch.no_grad():
        rows=torch.arange(16,device='cuda')
        reference,_=model(controls[ci[rows]],ids[rows])
        replay,_=again(controls[ci[rows]],ids[rows])
        error=float((reference-replay).abs().max())
    if error>1e-5:
        raise RuntimeError(f'Selected model reload mismatch: {error}')
    del again
    test,arrays=evaluate(model,'adapert',data['datasets']['test'],data['global_control'],len(data['names'])-1,True)
    np.savez_compressed(args.out/'native_test_predictions.npz',**arrays)
    result={**selection,'native_test':test,'source_interpretation':args.encoder,
        'primary_test_gene_PD':test[PRIMARY],'target_native_reference':.619,
        'RICO_target_passed':False,'production_promotion':False,
        'exact_author_code_reproduction':False,'fidelity_contract':'reports/paper_reproduction/v1_fidelity/CONTRACT.md',
        'sample_reload_max_absolute_error':error,'elapsed_seconds_this_invocation':time.monotonic()-start}
    save_json(args.out/'result.json',result)
    save_json(args.out/'progress.json',{'state':'completed','result':result})
    print('V1_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
