"""Summarize the fixed-budget signed-activity training comparison."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    r=json.loads((a.directory/'integration.json').read_text());arms=r['arms']
    result=dict(real_minus_shuffled={s:arms['real']['after'][s+'_PD']-arms['target_shuffled']['after'][s+'_PD'] for s in ('fit','tune','hold')},
        real_minus_control={s:arms['real']['after'][s+'_PD']-arms['decoder_control']['after'][s+'_PD'] for s in ('fit','tune','hold')},
        real_mechanism_effect={s:arms['real']['after'][s+'_PD']-arms['real']['mechanism_disabled'][s+'_PD'] for s in ('fit','tune','hold')},
        initial_parameter_hashes_match=len({v['initial_parameter_sha256'] for v in arms.values()})==1,
        training_stream_hashes_match=len({v['training_stream_sha256'] for v in arms.values()})==1)
    (a.directory/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
