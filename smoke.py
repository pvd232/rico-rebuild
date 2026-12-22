from pathlib import Path
from fractions import Fraction
import json
from viper import execution, publication, metrics, ontology
from viper.authoring import experiment,input,plan,replicate,stage,variant
from viper.stages import StageContext,build
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from verified_metrics import exact_mean,paired_gain

def load_json(path: Path):
    return json.loads(path.read_text())

@build(config=BuildConfig)
def validate(context: StageContext[BuildConfig]) -> None:
    a,b,n=json.loads(context.input_file("fixture").read_text())
    m=context.evaluate(exact_mean,Fraction(a),Fraction(n),require_certified=True)
    d=context.evaluate(paired_gain,Fraction(a),Fraction(b),Fraction(n),require_certified=True)
    dst=context.outputs["proof"]
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps([m.ref.digest,d.ref.digest]))

if __name__=='__main__':
    stage1=stage(validate,stage_id='check',file_access='declared',
        inputs=(input('fixture',path='fixture.json',data_role=DataRole.TRAIN),),
        outputs={'proof':output(relative_path='proof.json',loader=load_json,data_role=DataRole.TRAIN)},
        computations=(metrics.measure(exact_mean),metrics.measure(paired_gain)))
    ex=experiment(experiment_id='graph_smoke',variants=(variant('cpu',stages=(stage1,),estimator=stage1.outputs['proof']),),replicates=(replicate(seed=1221),))
    run=execution.run(plan(experiment=ex))
    print(run.status,run.path)
    print(run.output.read_text())
    for digest,fn in zip(load_json(run.output),[exact_mean,paired_gain],strict=True):
        raw=metrics.load(ontology.ArtifactRef(digest=digest))
        publication.verify_result(computation=fn,result=raw)
        print('verified',fn.__name__,digest,raw.value)
