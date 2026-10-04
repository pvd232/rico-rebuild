"""Bounded integration of rebuilt inputs; no experiment selection."""
import json
import signal
import time
from pathlib import Path
import numpy as np
import torch
import run_final_ablations as f
from full_basis_dependencies import DependencyBuilder,digest

OUT=Path('/home/machina/rico-controlstate-stopping-experiment/full_basis_dependency_sweep/20261001-v1')
def stage(name,**kw):
    signal.alarm(90)
    print('FULL_BASIS_CHECK',json.dumps(dict(stage=name,**kw)),flush=True)

def main():
    started=time.monotonic();stage('environment');env=f.load_environment()
    stage('source_operators');builder=DependencyBuilder(env,OUT,stage)
    rows=[]
    for k in (32,256):
        stage('materialize',K=k)
        d=f.response_basis(builder.y,k).flip(1).contiguous()
        state,pool=builder.materialize(d,d)
        stage('control_fit',K=k);builder.control_predictions(state)
        stage('graph_parity',K=k);graph=builder.install_graph(state)
        error=0.
        for split in ('fit','tune','hold'):
            roots=graph[split]['roots'][:64];actual=env[4].prepare(roots);cached=graph[split]['packs'][0]
            for key in ('seed','text'):
                error=max(error,float((actual[key]-cached[key]).abs().max()))
        assert error<1e-6,error
        idx=torch.arange(8,device='cuda');roots=env[4].roots['fit'][idx]
        before=env[4].prepare(roots[:1])['seed'];changed=env[4].values.clone();changed[0]+=100
        after=env[4].prepare(roots[:1],values=changed)['seed']
        assert torch.equal(before,after),'Query response leaked into its own graph'
        stage('teacher',K=k);teacher,opt=builder.teacher(k,123460)
        hist=builder.train_teacher(state,pool,teacher,opt,0,1,123460)
        stage('fresh_student',K=k);current=builder.environment(state)
        monitor=(idx,f.prepare(env[4],roots));model,cfg,initial=f.initialize(current,monitor,123460)
        assert not initial['predictor_checkpoint_loads']
        rows.append(dict(K=k,graph_parity_max=error,query_response_exclusion=True,
            teacher_loss=hist[-1]['losses'],family_sha256=digest(state['family']),
            control_family_sha256=digest(state['control_family']),basis_sha256=digest(d),
            keys_shape=list(state['keys'].shape),control_selected_epoch=state['control_selected_epoch']))
        del model,teacher,opt,state,pool,current
    signal.alarm(0)
    result=dict(passed=True,rows=rows,elapsed_seconds=time.monotonic()-started,source_recipe=builder.source_receipt)
    f.fresh.write(OUT/'dependency_integration.json',result)
    print('FULL_BASIS_CHECK_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
