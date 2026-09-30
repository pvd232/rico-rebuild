"""Separate old AG reweighting/content and verify neutral context modulation."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from diagnose_decoder_pressure import load_environment,load_model
from preserve_mechanism_warmstart import mechanism_hash
from check_shared_mechanism_decoder import evaluate
from probe_joint_process_activity import prepare,sha
from rico.domain.ag_context_route import configure_ag_route


def load_warm(a,env):
    receipt=json.loads((a.warm_run/'warmstart.json').read_text())
    path=a.warm_run/'baseline_learned_mechanism_fresh_AG.pt'
    assert sha(path)==receipt['checkpoint_sha256']
    model,cfg,_=load_model(a,env,'real','')
    saved=torch.load(path,map_location='cuda',weights_only=True)
    model.load_state_dict(saved['state_dict'],strict=True)
    assert mechanism_hash(model)==receipt['learned_mechanism_sha256']
    return model,cfg,saved,receipt


def main():
    p=argparse.ArgumentParser()
    for k in ('run','warm-run','graph-run','regulatory-assets','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    env=load_environment(a,'integration.json');training,graph,ctx,fit,ep,keys,shift,truth,offsets=env
    model,cfg,saved,receipt=load_warm(a,env)
    idx=torch.randperm(len(keys),device='cuda',generator=torch.Generator(device='cuda').manual_seed(142161))[:128]
    monitor=(idx,prepare(ep,ep.roots['fit'][idx]));before=mechanism_hash(model)
    result=dict(status='in_progress',execution={k:os.environ.get(k) for k in ('GITHUB_SHA','GITHUB_RUN_ID')},
        checkpoint_sha256=receipt['checkpoint_sha256'],graph_sha256=training['graph_sha256'],
        protocol='Checkpoint-only local layer interventions; no fitting/selection. All learned activity/decoder state retained. Layer interventions are not an additive decomposition of the final nonlinear prediction.',scores={})
    def score(label):
        scores,arrays=evaluate(model,ctx,keys,shift,truth,monitor,offsets)
        result['scores'][label]=scores
        (a.out/'route_diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
        print('ROUTE_SCORE',label,json.dumps(scores),flush=True)
        return arrays
    original=score('legacy_AG')
    for mode in ('dilution_only','content_only'):
        configure_ag_route(model.core,mode);score(mode)
    configure_ag_route(model.core,'legacy');model.core.active[8:]=[False]*4
    reference=score('old_AG_disabled');model.core.active[8:]=[True]*4
    configure_ag_route(model.core,'context_modulation')
    corrected=score('neutral_AG_context')
    result['neutral_prediction_max_abs']={s:float((corrected[s]['prediction']-reference[s]['prediction']).abs().max()) for s in truth}
    assert max(result['neutral_prediction_max_abs'].values())<5e-6
    model.activity.enabled=False;score('neutral_AG_context_activity_disabled');model.activity.enabled=True
    model.activity.shuffled=True;score('neutral_AG_context_checkpoint_activity_shuffle');model.activity.shuffled=False
    assert mechanism_hash(model)==before
    result.update(status='complete',mechanism_unchanged=True,seconds=time.perf_counter()-start,
                  interpretation='Context modulation is a bounded confidence adjustment inside the gene graph. Directed activity carries process-to-expression effects. Neutral initialization gives the established gene computation exactly; later usefulness needs matched training.')
    (a.out/'route_diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print('AG_ROUTE_DIAGNOSIS_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':main()
