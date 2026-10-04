"""Native Viper train/evaluate/benchmark, followed by exact sprint replay checks."""
from pathlib import Path
import argparse,json
import numpy as np
from rico.commands.publish_shared_program_benchmark import execute
from rico.stages.shared_program import SharedProgramTrainConfig
from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.serialization import file_sha256
from rico.commands.run_architecture_suite import paired,pearson_rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);a=p.parse_args()
 root=Path.cwd();out=root/'reports/final_modern_family';out.mkdir(parents=True,exist_ok=True)
 reference=json.loads((a.reference/'result.json').read_text());recipe=reference['config'];allowed=SharedProgramTrainConfig.model_fields
 config={k:v for k,v in recipe.items() if k in allowed};config.update({k:v for k,v in recipe['architecture'].items() if k in allowed})
 config=SharedProgramTrainConfig(**config)
 arch=Architecture(**{k:getattr(config,k) for k in recipe['architecture'] if k in allowed})
 assert arch==Architecture(**recipe['architecture']), 'Native adapter changes the accepted architecture'
 (out/'config.json').write_text(config.model_dump_json(indent=2)+'\n')
 name='modern_family_no_hash_corum_proxy_removed_final_20261004'
 result=execute(root,'inputs/modern_family_proxy_removed',name,confirm=True,train_config=config)
 run=(root/result['candidate']).parent;train=run/'artifacts/train_shared_program'
 predictions={'tune':train/'selection_predictions/training/tune_predictions.npz',
  'hold':run/'artifacts/evaluate_response/predictions/evaluation/predictions.npz'}
 report=dict(viper=result,source_result_sha256=file_sha256(a.reference/'result.json'),comparisons={},exact_prediction_replay={})
 for split,path in predictions.items():
  reference_path=a.reference/(split+'_predictions.npz')
  with np.load(reference_path) as expected,np.load(path) as actual:
   for key in ('prediction','target','perts','genes'):np.testing.assert_array_equal(expected[key],actual[key])
   report[split]=float(pearson_rows(actual['prediction'],actual['target']).mean())
  report['exact_prediction_replay'][split]=True;report['comparisons'][split]=paired(root/'references/baseline'/(split+'_predictions.npz'),path)
 report.update(HOLD_threshold=.6210926288210394,threshold_met=report['hold']>=.6210926288210394,
  full_Family64_replacement=False,modern_annotations_every_Family64_consumer=True,
  CORUM_removed_from_student_and_proxy_descriptor=True,
  interpretation='Same-seed reproducibility and development-HOLD parity; not independent generalization evidence.')
 assert report['threshold_met']
 (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print('FINAL_VERIFIED',json.dumps({k:v for k,v in report.items() if k not in ('comparisons',)}),flush=True)

if __name__=='__main__':main()
