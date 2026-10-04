"""Bounded frozen-query family-logit scale check after descriptor reconstruction."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_modern_family_screen as s
c=s.c
SPECS={'current':{},'family144_weight8':{'similarity':True,'frozen_student':True,'family_weight':8.},
       'family144_weight12':{'similarity':True,'frozen_student':True,'family_weight':12.},
       'family64_weight6':{'similarity':True,'frozen_student':True,'family_weight':6.,'similarity_rank':64}}
BASE_DATA=s.data_for


def data_for(args,data,variant):
    out=BASE_DATA(args,data,variant);spec=SPECS[variant];out['inference_family_weight']=spec.get('family_weight',4.)
    if spec.get('similarity_rank'):out['similarity']={sp:x[:,:64] for sp,x in out['similarity'].items()}
    return out


def predict(model,data):
    pred,stats=c.a.frozen.predict(model,data,.2,data['inference_family_weight'],data['memory'])
    for sp in c.a.SPLITS:
        for suffix in ('','_q_only'):pred[sp]['gene_delta'+suffix]=np.asarray(pred[sp]['coefficients'+suffix]@data['decoder'].T+data['shifts'][sp],np.float32)
    return pred,stats


def activate():s.SPECS=SPECS;s.data_for=data_for;c.pop.predict=predict


def prepare(args):
    s.prepare(args);protocol=c.panel.read_json(args.out/'protocol.json')
    protocol.update(rationale='At canonical seed, current family logit std0.678 vs new144 std0.343 and new64 std0.521. Test nearest simple spread-matched weights8 and6, plus historical12. Fixed before scores.',
        changed='Separate family similarity and its inference weight only; student queries/teacher/coefficients/control path fixed',
        selection='mean TUNE across paired seeds; all HOLD after frozen configuration/prediction hashes',
        training_inference_alignment='diagnostic inference-only test; prior training remains current family/weight4. Any winning setting requires aligned student confirmation before production adoption')
    c.write(args.out/'protocol.json',protocol)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args();activate();c.a.readout.guard()
    if args.phase=='prepare':prepare(args)
    else:getattr(s,args.phase)(args)
if __name__=='__main__':main()
