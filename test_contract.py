import unittest
from panel import *
from controls import validate
from comparisons import *
from copy import deepcopy

class Contract(unittest.TestCase):
    def test_values(self):
        np.random.seed(123)
        a,b=np.random.randn(2,5000).astype('f4')
        self.assertLess(abs(bin_score(a,b)/UNIT-np.corrcoef(a,b)[0,1]),1e-12)
        self.assertEqual(bin_score(a,-a),-UNIT)
        with self.assertRaises(ValueError):bin_score(a,a*0)
        with self.assertRaises(ValueError):as32(np.array([0.1]*5000))
        self.assertEqual(align(['x','y'],['y','x']),[1,0])
        with self.assertRaises(ValueError):align(['x','x'],['x','y'])

    def test_interaction(self):
        s={g:{a:np.zeros((3,8),dtype='i8') for a in P['arms']} for g in P['static']}
        for a,q in dict(G180=13,W180=4,G=6,R=2,J=4,Q=5,D=8).items():
            s['both'][a][:]=q
        s['direct']['G180'][:]=7
        ds={k:int((a-b)[0,0]) for k,a,b in contrasts(s)}
        for key,value in [('both/G180-W180',9),('both/W_by_G',5),('both/D-J',4),('both/J-Q',-1),('static_by_G180',2)]:
            self.assertEqual(ds[key],value)
        values=dict(endpoints(list(range(8)),'tune',s))
        for k in ['lower','upper']:
            x,n=values['all/both/G180-W180/'+k]
            self.assertEqual(x/n,Fraction(9,UNIT))
        self.assertEqual(len(values),163)

    def test_independent_audit(self):
        from verify_panel import recompute
        rng=np.random.default_rng(9)
        s={g:{a:rng.integers(-UNIT,UNIT,size=(3,82)) for a in P['arms']} for g in P['static']}
        raw=''.join(str(v)+'\n' for j in jobs() for v in s[j['key'].split('_')[0]][j['arm']][j['seed']-123464])
        names=list(map(str,range(82)))
        truth=dict(recompute(names,'tune',raw))
        self.assertEqual(len(truth),163)
        for key,a in endpoints(names,'tune',s):
            self.assertEqual(truth[key],(a[0]-a[1])/a[2] if len(a)==3 else Fraction(a[0],a[1]))
        with self.assertRaises(ValueError):dict(recompute(names,'tune',raw+'0\n'))

    def test_tamper(self):
        from controls import sha
        j=next(jobs())
        g=dict(own_root=5,hidden=341,parity=True,packed=True,proxy=True,visible=True,repeat=True)
        r=dict(**j,changed=[],trainable=[],steps=[],active_ops=list('abcdefghijkl'),
               files=dict.fromkeys(['predictions.npz','delta_state.pt']),protocol=sha(HERE/'protocol.json'),preflight=g)
        validate(r,j)
        for k,v in [('seed',1),('steps',[{}]),('changed',['decoder']),('preflight',{**g,'packed':False}),
                    ('static',False),('trainable',['step_weight']),('W180_sha256','wrong')]:
            with self.assertRaises(ValueError):validate({**r,k:v},j)
if __name__=='__main__':unittest.main(verbosity=2)
