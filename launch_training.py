"""Drive disjoint frozen continuations. No evaluation data on this host."""
from pathlib import Path
import time,json,sys,os
from workflow import train_one
from plan import P,PROTOCOL
def main():
    root=Path('../completed')
    root.mkdir(exist_ok=True)
    for key in sys.argv[1:] or P['checkpoints']:
        assert key in P['checkpoints']
        if (root/(key+'.json')).exists(): continue
        print(time.ctime(),'starting',key,flush=True)
        artifact,digest=train_one('inputs/'+key+'.zip','contracts/'+key+'.json',root/key)
        record={'key':key,'protocol':PROTOCOL,'run':str(artifact.run_id),'manifest':digest,'pointer':artifact.pointer.model_dump(mode='json')}
        stage=root/(key+'.partial')
        with stage.open('w') as f:
            json.dump(record,f,indent=2)
            f.flush()
            os.fsync(f.fileno())
        stage.rename(root/(key+'.json'))
        print(time.ctime(),'verified',key,digest,flush=True)
if __name__=='__main__':main()
