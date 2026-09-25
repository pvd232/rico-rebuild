"""Bind one preregistered model configuration to one resumable Actions job."""
import argparse,sys
from pathlib import Path
from rico.experiments import regulatory_upgrade_campaign as campaign
from rico.experiments import regulatory_upgrade_baseline as baseline
from rico.experiments import asymmetric_family64_oof as base


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--alphagenome',default='off')
    args=p.parse_args()
    core=campaign.configs('core',args.alphagenome)
    extension=campaign.configs('extensions',args.alphagenome)
    configurations=core+extension
    if not 0<=args.index<len(configurations):raise ValueError('invalid preregistered configuration index')
    selected=configurations[args.index]
    group='core' if args.index<len(core) else 'extensions'
    campaign.configs=lambda *unused,**kw:[selected]
    campaign.baseline=baseline.replay
    original_code=campaign.code_refs
    campaign.code_refs=lambda:{**original_code(),str(Path(__file__)):base.sha(Path(__file__)),
        str(Path(baseline.__file__)):base.sha(Path(baseline.__file__))}
    campaign.run(args.output,args.data,args.seed,group,args.alphagenome)

if __name__=='__main__':main()
