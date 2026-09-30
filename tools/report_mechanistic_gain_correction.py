"""Compare the fixed constrained run with its completed unconstrained control."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--corrected',type=Path,required=True)
    args=parser.parse_args()
    old=json.loads((args.reference/'full_training.json').read_text())
    new=json.loads((args.corrected/'full_training.json').read_text())
    assert old['status']==new['status']=='complete'
    assert old['checkpoint_sha256']==new['checkpoint_sha256']
    assert old['graph']['graph_sha256']==new['graph']['graph_sha256']
    bound=new['protocol']['ag_projection_bound'];assert bound==1.
    result={'scope':'One fixed subsequent development experiment; no checkpoint or gain-bound search.',
            'ag_projection_bound':bound,'arms':{}}
    for name,arm in new['arms'].items():
        prior=old['arms'][name]
        assert arm['training_stream_sha256']==prior['training_stream_sha256']
        assert arm['trained_epochs']==prior['trained_epochs']==16
        for row in arm['history']:
            geometry=row['AG_map_geometry']
            assert max(geometry['first_max'],geometry['second_max'])<=bound+1e-5
            assert geometry['combined_max']<=bound**2+1e-5
        result['arms'][name]={
            'scores':arm['after'],
            'delta_from_same_unconstrained_arm':{s:arm['after'][s+'_PD']-prior['after'][s+'_PD'] for s in ('tune','hold')},
            'initial_projection_only_delta':{s:arm['initial'][s+'_PD']-arm['unconstrained_initial'][s+'_PD'] for s in ('tune','hold')},
            'training_delta_from_projected_start':{s:arm['after'][s+'_PD']-arm['initial'][s+'_PD'] for s in ('tune','hold')},
            'final_AG_geometry':arm['history'][-1]['AG_map_geometry'],
            'clipped_steps':sum(r['clipped_steps'] for r in arm['history'])}
    real=new['arms']['real']
    result['real_vs_controls']={other:{s:real['after'][s+'_PD']-new['arms'][other]['after'][s+'_PD'] for s in ('tune','hold')}
                                for other in ('AG_continuation','target_shuffled')}
    result['real_loss_pressure']={epoch:{loss:{which:row[which]['log_scale_pressure'] for which in ('first','second')}
                                               for loss,row in values.items()}
                                      for epoch,values in real['AG_signed_loss_pressure'].items()}
    result['pressure_interpretation']='Positive radial log-scale pressure favors increasing that map under gradient descent; first minibatch snapshots only. Adam updates and projection effects are recorded separately. Degenerate top singular values are not assigned a unique spectral direction.'
    result['real_Adam_projection_updates']=real['AG_projection_updates']
    (args.corrected/'gain_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
