"""Two matched substitutions isolating the contents of the mixed source view.

Everything outside the source256 block of the Family144 builder stays fixed.
Repaired PPI-only and restart-only artifacts come from the same recorded GRN
recovery experiment as the present mixed PPI/Joung source artifact.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_prior_dedup as d

c,m,R=d.c,d.m,d.R
MODES=('source_ppi_only','source_restart_only')
GRN=d.EXP/'grn_recovery_comparison/36109862564/features'


def prepare(args):
    d.ARMS=MODES;d.prepare(args)
    protocol=c.panel.read_json(args.out/'protocol.json');protocol.update(intervention='Replace only PPI_Joung_source256 with same-run repaired PPI-only or restart-only source view; rebuild grouped-ridge Family144 and matched student.',source_revision='5480fe7e3ebf4d84aac2de99defc6699068fb5b6c244a39dd48a180df926b8b7');c.write(args.out/'protocol.json',protocol)


def build(args):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef
    d.b.guard();root=c.panel.read_json(args.out/'protocol.json');provider=GcsProvider(args.out,'mantra-mlfg-prod-uscentral1-8e7a');snap=GcsStageResultSnapshotRef(kind='gcs',bucket='mantra-mlfg-prod-uscentral1-8e7a',prefix='viper',owner='pvd232',workspace='rico_rebuild',revision=root['source_revision']);manifest=list(provider.list_files(snap))
    report=c.panel.read_json(d.BUILDER/'family_build.json');names=report['names'];old=c.load(d.BUILDER/'family_source_blocks.npz');x=c.load(d.SOURCE/'source_arrays.npz');original=c.load(R/'descriptor.npz');append=np.concatenate([original['interaction_'+sp] for sp in d.SPLITS]);response=c.load(R/'response_targets.npz');targets={sp:response['rebuilt_'+sp] for sp in ('fit','tune')}
    receipts=[]
    for mode,file in zip(MODES,('ppi_only_src.npz','restart_only_src.npz')):
        source=GRN/file;items=[v for v in manifest if v.path.endswith('/features/'+file)];assert len(items)==1;assert c.base.sha(source)==items[0].sha256
        z=c.load(source);lookup={str(v):i for i,v in enumerate(z['hgnc_ids'])};indices=np.array([lookup[str(v)] for v in x['hgnc_ids']]);feature=m.l2(z['E'][indices]);blocks=[feature if name=='PPI_Joung_source256' else old[name] for name in names]
        d.fit_descriptor(args.out/'descriptors'/mode,blocks,report['penalties'],append,names,x['names'],targets);receipts.append({'mode':mode,'file':file,'sha256':items[0].sha256,'source_path':items[0].path,'changed_block':'PPI_Joung_source256'})
    c.write(args.out/'source_receipts.json',{'snapshot':snap.model_dump(mode='json'),'files':receipts})


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','build','students','evaluate','verify'));p.add_argument('--out',type=Path,required=True);p.add_argument('--confirm');args=p.parse_args();d.ARMS=MODES
    if args.phase in ('prepare','build'):globals()[args.phase](args)
    else:getattr(d,args.phase)(args)


if __name__=='__main__':main()
