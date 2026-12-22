from tempfile import TemporaryDirectory
import unittest,json
from controls import *
from comparisons import endpoints
from verify_panel import recompute
from panel import UNIT
import numpy as np
from fractions import Fraction

class Receipts(unittest.TestCase):
    def test_all_work_orders(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            for j in jobs():
                ops=list('abcdefghijkl')[int(not j['static']):]
                names=['step_weight'] if 'W' in j['train'] else []
                if 'G' in j['train']:
                    names.extend(f'core.layers.{i}.messages.{op}.{term}'
                        for i in [0,1] for op in ops for term in ['source.weight','target.weight','value.weight','attention'])
                folder=root/j['key']/j['arm'];folder.mkdir(parents=True)
                trace=[dict(step=i+1,grad=dict.fromkeys(j['train'],1.0),loss=1.,movement=.001,preclip=1.,
                         **{k:1. for k in ['annotation_CE','query_CE'] if j[k]}) for i in range(j['updates'])]
                g=dict(own_root=5,hidden=341,parity=True,packed=True,proxy=True,visible=True,repeat=True)
                files={}
                for f in ['predictions.npz','delta_state.pt']:
                    (folder/f).write_bytes((j['id']+f).encode())
                    files[f]=sha(folder/f)
                receipt=dict(**j,changed=names,trainable=names,steps=trace,active_ops=ops,
                             files=files,protocol=PROTOCOL,preflight=g)
                (folder/'receipt.json').write_text(json.dumps(receipt))
            self.assertEqual(len(lock(root)),48)
            (folder/'delta_state.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'substitution'):lock(root)

    def test_hold_audit(self):
        names='ZCRB1 GFER RNMT ELP5 SAP18 SRBD1 MTPAP CDC123'.split()+list(map(str,range(264)))
        rng=np.random.default_rng(981)
        s={g:{a:rng.integers(-UNIT,UNIT,size=(3,len(names))) for a in P['arms']} for g in P['static']}
        raw=''.join(str(v)+'\n' for j in jobs() for v in s[j['key'].split('_')[0]][j['arm']][j['seed']-123464])
        exact=dict(recompute(names,'hold',raw))
        self.assertEqual(len(exact),489)
        for key,a in endpoints(names,'hold',s):
            self.assertEqual(exact[key],(a[0]-a[1])/a[2] if len(a)==3 else Fraction(a[0],a[1]))

if __name__=='__main__':unittest.main(verbosity=2)
