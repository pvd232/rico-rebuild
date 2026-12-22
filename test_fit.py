import unittest
import torch
import torch.nn as nn
from fit import target,ce,allowlist,optimizer,objective
from plan import P,schedule,jobs,fresh

class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(1)

    def test_plan(self):
        work=list(jobs())
        self.assertEqual(len({x['id'] for x in work}),48)
        self.assertEqual(sum(x['updates']>0 for x in work),36)
        ids=list(map(str,range(1703)))
        self.assertEqual(fresh(ids),fresh(ids[::-1]))
        self.assertEqual(len(fresh(ids)['validation']),272)
        with self.assertRaises(ValueError):fresh(ids[:-1]+[ids[0]])
        for seed in P['seeds']:
            hits=[0]*1703
            for rows,h in schedule(1703,seed):
                self.assertEqual(len(set(h)),341)
                self.assertTrue(set(rows)<=set(h))
                for i in rows:hits[i]+=1
            self.assertEqual((min(hits),max(hits)),(13,14))

    def test_dense_gradient(self):
        y=torch.randn(111,20,requires_grad=True)
        t=target(y)
        self.assertFalse(t[1].requires_grad)
        self.assertFalse((t[0]==torch.arange(len(y))[:,None]).any())
        z=torch.randn(111,11,dtype=torch.float64,requires_grad=True)
        rows=torch.arange(10)
        a=ce(z,rows,t)
        p=torch.zeros(111,111).scatter(1,*t)
        u=nn.functional.normalize((z-z.mean(0))/z.std(0,unbiased=False),dim=1)
        b=-(p*(u@u.T/.1).fill_diagonal_(-1e9).log_softmax(1)).sum(1)[rows].mean()
        g,h=[torch.autograd.grad(x,z)[0] for x in (a,b)]
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(g,h)
        self.assertGreater(g[10:].norm(),0)

    def test_routes(self):
        for arm in P['arms']:
            model=nn.Module()
            model.step_x=torch.randn(110,17)
            model.step_weight=nn.Parameter(torch.randn(17,8))
            model.decoder=nn.Linear(8,8)
            model.core=nn.Module()
            model.core.active=[False]+[True]*11
            model.core.layers=nn.ModuleList([nn.Module(),nn.Module()])
            for l in model.core.layers:
                l.messages=nn.ModuleDict()
                for i in range(12):
                    o=nn.Module()
                    o.source=nn.Linear(8,8,bias=False)
                    o.target=nn.Linear(8,8,bias=False)
                    o.value=nn.Linear(8,8,bias=False)
                    o.attention=nn.Parameter(torch.randn(8))
                    l.messages[str(i)]=o
            def bank(m,e,h):
                x=m.step_x@m.step_weight
                for layer in m.core.layers:
                    o=layer.messages['1']
                    x=torch.tanh(o.value(x)+o.target(x)+o.source(x)*o.attention)
                return m.decoder(x)
            params,names=allowlist(model,arm)
            self.assertEqual(len(names),88*('G' in P['arms'][arm]['train'])+('W' in P['arms'][arm]['train']))
            self.assertFalse(any('.messages.0.' in k or 'decoder' in k for k in names))
            if not names:continue
            opt=optimizer(params)
            snap={k:v.clone() for k,v in model.state_dict().items()}
            rows=torch.arange(12);mask=torch.arange(110)<21
            t=target(torch.randn(110,15))
            with self.assertRaises(ValueError):objective(model,None,arm,rows,~mask,t,bank)
            val,terms=objective(model,None,arm,rows,mask,t,bank)
            if arm=='D': torch.testing.assert_close(val,sum(terms.values())/2)
            val.backward();opt.step()
            changed={k for k,v in model.state_dict().items() if not torch.equal(snap[k],v)}
            self.assertTrue(changed and changed<=set(names))
            self.assertEqual('step_weight' in changed,'W' in P['arms'][arm]['train'])
            self.assertEqual(any('messages' in k for k in changed),'G' in P['arms'][arm]['train'])

if __name__=='__main__':unittest.main(verbosity=2)
