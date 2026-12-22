"""Check the delivered work orders and internal source pins without opening data."""
import hashlib,json
from pathlib import Path
from plan import P,HERE,PROTOCOL,jobs
from controls import require,sha

def audit():
    items=list(jobs())
    expected=json.loads((HERE/'jobs.json').read_text())
    require(expected==dict(protocol_sha256=PROTOCOL,jobs=items),'protocol mismatch')
    require(len(items)==48 and len({x['id'] for x in items})==48,'duplicate work order')
    require(len([j for j in items if j['updates']])==36,'wrong treatment count')
    require({j['key'] for j in items}==set(P['reference_predictions']),'missing predictions')
    for m in ('model_sha256','W180_sha256'):
        require(len({j[m] for j in items})==6,'duplicate or absent input pin')
    proof=HERE/'smoke-evidence'
    require(sha(proof/'manifest.json')=='14b9ff1387578b1272516fd5182801511fc515adc0cbd8909208d3679e0eb7de','manifest')
    entries=json.loads((proof/'manifest.json').read_text())['entries']
    require(len(entries)==23,'export count')
    for item in entries:
        require(sha(proof/item['path'])==item['sha256'],'changed export')
    from pins import AVERAGE,PAIRED
    rows=[json.loads(x)['producer'] for x in (HERE/'test-viper.jsonl').read_text().splitlines()]
    for row,(name,pin,q) in zip(rows,[('exact_mean',AVERAGE,'1/2'),('paired_gain',PAIRED,'1/4')],strict=True):
        data=json.loads(row['evidence'])
        obs=data['observation']
        require(row['run_id']=='01MADYW1V69N3K5AX95W0VD2KR' and row['stage_id']=='check','fixture producer')
        require(data['metric_id']==name and obs['status']=='certified' and obs['specification_sha256']==pin,'fixture proof')
        require(obs['exact']==[['value',q]],'fixture value')
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha(HERE/name)==h,name)
    print('Verified source inventory, 48 unique work orders and input bindings.')
if __name__=='__main__':audit()
