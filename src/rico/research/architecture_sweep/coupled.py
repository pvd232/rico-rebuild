"""Coverage-capable regulatory decoder, as one signed-plus-free factorization.

This staged block tests a component in the original architecture proposal that a
strict TF-only decoder cannot express: responses outside the curated target mask.
There is one network, one optimizer, one checkpoint and one output matrix product.
"""
from __future__ import annotations
import argparse
import os
import shutil
from pathlib import Path
import torch
from . import data
from .io import read,write,sha,log,publish
from .configs import coupled_suite
from .model import Config,response_loss
from .runner import model_for,forward

PARENT=Path('/home/machina/rico-controlstate-stopping-experiment/architecture_sweep_clean_v2/36155644456')
DATA_SHA='ba704df62ba7739a0ff74394b2dfedb3784b21fb35d93bb8ca0d0339f4cd7c47'


def initialize(root: Path):
    root.mkdir(parents=True,exist_ok=True)
    if sha(PARENT/'data'/'prepared.pt')!=DATA_SHA:raise ValueError('Shared clean prepared data changed')
    if not (root/'data').exists():(root/'data').symlink_to(PARENT/'data',target_is_directory=True)
    (root/'baseline').mkdir(exist_ok=True)
    shutil.copy2(PARENT/'baseline'/'result.json',root/'baseline'/'result.json')
    spec={'schema':'rico.coupled-regulatory-decoder.spec.v1','parent_run':36155644456,
        'parent_data_sha256':DATA_SHA,'parent_data_cloud':read(PARENT/'data'/'cloud_snapshot.ref.json')['snapshot'],
        'primary_fits':438,'companion_fits':72,'combined_planned_fits':510,
        'seeds':list(data.SEEDS),'canonical_seed':123457,'configs':[c.record() for c in coupled_suite()],
        'decoder':'one activity vector [named TF activities; 32 free programs] times [signed masked TF readout; free program readout]',
        'not_an_ensemble':True,'independently_trained_experts':False,'prediction_averaging':False,
        'controls':'pure signed decoder in primary campaign; free-sign/shuffled-sign and matched-capacity empirical controls here',
        'mechanistic_scope':'sign constraints apply only to supported local TF effects; free programs and total gene response are unconstrained',
        'selection':'three-seed mean TUNE; HOLD only reporting; default model unchanged',
        'registration':'separate staged companion after primary launch; no untouched-HOLD claim',
        'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA')}
    write(root/'campaign_spec.json',spec)
    p=data.load(root/'data','multimodal');passed=[]
    for selector in ('none','gumbel','rl'):
        cfg=Config(representation='heterogeneous',head='signed',free_programs=32,selector=selector)
        model=model_for(cfg,p);model.eval();rows=p['rows']['fit'][:4]
        pred,aux=forward(model,p,'fit',rows,None if selector=='none' else selector)
        loss=response_loss(pred,p['fit_values'][:4],p['output_scale']).mean()
        if selector=='rl':loss=loss+(torch.arange(4,device='cuda')*aux['log_probability']).mean()
        loss.backward()
        if not torch.isfinite(loss) or model.reg.free_readout.grad.abs().sum()==0:
            raise ValueError('Coupled real-data gradient failure')
        if model.empirical is not None or model.clip is not None:raise ValueError('Independent prediction heads are forbidden')
        passed.append(selector);del model,loss,pred,aux;torch.cuda.empty_cache()
    (root/'registration').mkdir(exist_ok=True)
    shutil.copy2(root/'campaign_spec.json',root/'registration'/'campaign_spec.json')
    write(root/'registration'/'smoke.json',{'real_data_cases':passed,'single_decoder_verified':True,'HOLD_read':False})
    code=root/'registration'/'code';code.mkdir(exist_ok=True)
    for path in Path(__file__).parent.glob('*.py'):shutil.copy2(path,code/path.name)
    ref=publish(root/'registration',f'experiments/architecture_sweep_coupled_v2/{root.name}/registration')
    log('COUPLED_DECODER_SWEEP_READY',{'fits':72,'snapshot':ref['snapshot'],'real_data_gradient_cases':passed})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path)
    initialize(parser.parse_args().root)
