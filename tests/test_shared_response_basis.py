import unittest
import torch
from rico.domain.archive.shared_response_basis import AdaptiveProgramDecoder, fixed_target_varpro


class SharedBasisChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19291)
        self.d=torch.linalg.qr(torch.randn(20,4),mode='reduced')[0]

    def test_frozen_learned_initial_parity_and_dynamic_values(self):
        frozen=AdaptiveProgramDecoder(self.d,1,3,False)
        learned=AdaptiveProgramDecoder(self.d,1,3,True)
        learned.load_state_dict(frozen.state_dict())
        y=torch.randn(6,20);w=torch.softmax(torch.randn(2,6),1);activity=torch.randn(2,20,1)
        coefficients=w@learned.donor_values(y)
        torch.testing.assert_close(frozen(w@frozen.donor_values(y),activity),learned(coefficients,activity),rtol=0,atol=0)
        self.assertFalse(frozen.donor_values(y).requires_grad)
        self.assertTrue(learned.donor_values(y).requires_grad)
        before=learned.donor_values(y).detach().clone()
        opt=torch.optim.Adam([learned.basis],lr=.001)
        learned(coefficients,activity).square().mean().backward()
        self.assertGreater(float(learned.basis.grad.norm()),0)
        opt.step();learned.retract_basis()
        self.assertGreater(float((learned.donor_values(y)-before).norm()),0)
        torch.testing.assert_close(learned.basis.T@learned.basis,torch.eye(4),atol=1e-6,rtol=0)
        torch.testing.assert_close(frozen.basis,self.d,rtol=0,atol=0)

    def test_contracted_basis_gradient_matches_dense(self):
        head=AdaptiveProgramDecoder(self.d,1,3,True)
        y=torch.randn(6,20);w=torch.softmax(torch.randn(2,6),1);activity=torch.randn(2,20,1)
        grads=[];outputs=[]
        for execution in ('reference','contracted'):
            head.zero_grad(set_to_none=True);head.execution=execution
            output=head(w@head.donor_values(y),activity)
            output.square().mean().backward()
            outputs.append(output.detach());grads.append(head.basis.grad.clone())
        torch.testing.assert_close(outputs[0],outputs[1],atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(grads[0],grads[1],atol=2e-6,rtol=2e-5)

    def test_basis_gradient_includes_donor_encoding(self):
        d=self.d.double().requires_grad_();y=torch.randn(6,20,dtype=torch.float64)
        w=torch.softmax(torch.randn(2,6,dtype=torch.float64),1)
        target=torch.randn(2,20,dtype=torch.float64)
        fn=lambda q: ((w@(y@q))@q.T-target).square().mean()
        grad=torch.autograd.grad(fn(d),d)[0]
        direction=torch.randn_like(d);direction/=direction.norm();eps=1e-5
        finite=(fn(d+eps*direction)-fn(d-eps*direction))/(2*eps)
        torch.testing.assert_close((grad*direction).sum(),finite,atol=1e-7,rtol=1e-5)

    def test_varpro_target_dimension_normalization(self):
        q=torch.randn(9,3,dtype=torch.float64,requires_grad=True)
        y=torch.randn(9,5,dtype=torch.float64)
        a=fixed_target_varpro(q,y);b=fixed_target_varpro(q,y.repeat(1,2))
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
        ga=torch.autograd.grad(a,q)[0];gb=torch.autograd.grad(b,q)[0]
        torch.testing.assert_close(ga,gb,atol=1e-10,rtol=1e-10)


if __name__=='__main__':unittest.main()
