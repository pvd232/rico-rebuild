"""Close the PPI/fusion balance boundary left by a monotonic first screen."""
from __future__ import annotations
import argparse,gc,os,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_fusion_closeout as z
d,c,s,R=z.d,z.c,z.s,z.R
PARENT=d.EXP/'direct_mil_fusion_closeout/36357540521-1'
OPTIONS={'ppi2':2.,'ppi8':8.,'ppi_only':1.}


def prepare(args):
    d.b.guard();args.out.mkdir(parents=True,exist_ok=False);(args.out/'code').mkdir()
    cloud=c.panel.read_json(PARENT/'cloud_results.ref.json');assert cloud['all_cloud_files_verified']
    assert c.panel.read_json(PARENT/'runner_verification.json')['maximum_absolute_error']==0.
    for name in ('inputs','teacher'):shutil.copytree(PARENT/name,args.out/name)
    c.write(args.out/'protocol.json',{'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID'],
        'parent_viper':cloud['snapshot'],'rationale':'Previous TUNE rose monotonically through PPI weights0,0.5,1; close this unresolved boundary with saved representations.',
        'options':OPTIONS,'fixed':'Shared fusion288, student176, rebuilt common-identity teacher, all source support and control/response contracts',
        'gate':'If best TUNE is within0.005 of fusion reference0.359344051, fit aligned fixed and diagonal-learned heads; otherwise stop without further fitting.',
        'diagonal_metric':'Same288 coordinates, gradient restricted to diagonal; retains source axes and limits capacity to288 scalars',
        'source_identifier_corrections_pending':True,'FIT_used_for_fitting':True,'TUNE_used_for_selection_only':True,
        'FIT_plus_TUNE_refit':False,'HOLD_response_truth_access_before_prediction_freeze':False})


def head_for(option,diagonal=False):
    head=z.SimilarityHead(OPTIONS[option]).cuda()
    if option=='ppi_only':
        with torch.no_grad():head.metric.weight[:256].zero_()
    if diagonal:
        mask=torch.eye(288,device='cuda')
        head.metric.weight.register_hook(lambda grad:grad*mask)
    return head


def record(args,model,head,data,mode,truth,history,reused):
    folder=args.out/'heads'/f'{mode}_s123460';folder.mkdir(parents=True)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in head.state_dict().items()},'ppi_scale':head.ppi_scale},folder/'head.pt')
    data['hashes']['similarity_head']=c.base.sha(folder/'head.pt')
    s.SPECS[mode]={};row=s.record(args,model,data,mode,123460,truth,history,reused=reused)
    row.update(changed_components=['similarity.fusion_ppi_balance',*([] if reused else ['aligned_student_training'])],
        shared_identity_all_consumers=True,legacy_family64_in_teacher=False,legacy_family64_in_similarity=False,
        training_inference_aligned=not reused,teacher_checkpoint_sha256=data['hashes']['teacher'],
        similarity_head_sha256=data['hashes']['similarity_head'],source_identifier_corrections_pending=True)
    return row


def train(args):
    d.b.guard();truth={sp:c.load(R/'labels'/(sp+'.npz'))['gene_delta'] for sp in ('fit','tune')};rows=[]
    ck=torch.load(PARENT/'arms/shared_fixed_s123460/model.pt',map_location='cuda',weights_only=False)
    for option in OPTIONS:
        head=head_for(option).eval()
        with torch.no_grad():data=z.make_data(args.out,head)
        model=c.a.learning.initialize({'seed':123460},data);model.load_state_dict(ck['state_dict']);model.eval()
        rows.append(record(args,model,head,data,option,truth,[],True))
    best=max(rows,key=lambda v:v['tune_PD']);gate=best['tune_PD']>=.35934405117351026-.005
    c.write(args.out/'balance_selection.json',{'selected':best['variant'],'TUNE':{v['variant']:v['tune_PD'] for v in rows},'training_gate':gate,'HOLD_truth_opened':False})
    if gate:
        original=z.SimilarityHead
        option=best['variant']
        try:
            for diagonal in (False,True):
                def factory(scale):
                    head=original(OPTIONS[option]).cuda()
                    if option=='ppi_only':
                        with torch.no_grad():head.metric.weight[:256].zero_()
                    if diagonal:
                        mask=torch.eye(288,device='cuda');head.metric.weight.register_hook(lambda grad:grad*mask)
                    return head
                z.SimilarityHead=factory
                mode='shared_metric' if diagonal else 'shared_fixed'
                model,head,data,history=z.train_student(args.out,mode,OPTIONS[option],truth)
                label='aligned_diagonal_'+option if diagonal else 'aligned_fixed_'+option
                rows.append(record(args,model,head,data,label,truth,history,False))
                del model,head,data;gc.collect();torch.cuda.empty_cache()
        finally:z.SimilarityHead=original
    c.write(args.out/'tune_records.json',rows)
    eligible=[v for v in rows if v['training_inference_aligned']]
    c.write(args.out/'tune_freeze.json',{'selected':max(eligible,key=lambda v:v['tune_PD'])['variant'] if eligible else None,
        'TUNE':{v['variant']:v['tune_PD'] for v in rows},'HOLD_truth_opened_for_new_arms':False,
        'prediction_hashes':{v['arm']:v['hold_prediction_sha256'] for v in rows}})


def verify(args):
    d.b.guard()
    for row in c.panel.read_json(args.out/'results.json'):
        h=torch.load(args.out/'heads'/row['arm']/'head.pt',map_location='cuda',weights_only=False)
        head=z.SimilarityHead(h['ppi_scale']).cuda().eval();head.load_state_dict(h['state_dict'])
        with torch.no_grad():data=z.make_data(args.out,head)
        model=c.a.learning.initialize({'seed':123460},data);arm=args.out/'arms'/row['arm']
        model.load_state_dict(torch.load(arm/'model.pt',map_location='cuda',weights_only=False)['state_dict']);model.eval()
        actual,_=c.pop.predict(model,data)
        for sp in d.SPLITS:
            for k,v in c.load(arm/(sp+'.npz')).items():np.testing.assert_array_equal(actual[sp][k],v)
    c.write(args.out/'runner_verification.json',{'verified':True,'maximum_absolute_error':0.,'source_commit':os.environ['GITHUB_SHA'],'github_run_id':os.environ['GITHUB_RUN_ID']})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','train','evaluate','verify'));p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.phase=='evaluate':z.it.norm.evaluate(args)
    else:globals()[args.phase](args)
if __name__=='__main__':main()
