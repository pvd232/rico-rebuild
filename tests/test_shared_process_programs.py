import torch
from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder, replace_optimizer_parameter
from test_mechanism_activity import toy


def test_new_program_reaches_unannotated_gene_and_retains_joint_gradients():
    base=MechanismActivity(toy(),device='cpu');base.execution='fused'
    p=ProcessPrograms(base,toy(),2)
    with torch.no_grad():p.U.fill_(.2);p.V.fill_(.3)
    value=p(torch.tensor([0,1]))
    assert value[:,0,-1].abs().min()>0
    assert torch.equal(value[:,:,:-1],base(torch.tensor([0,1])))
    value.square().sum().backward()
    for v in (p.U,p.V,base.seed_logits):assert v.grad is not None and v.grad.abs().sum()>0


def test_expansion_preserves_old_function_and_has_bounded_program_influence():
    torch.manual_seed(41);basis=torch.randn(17,5);coeff=torch.randn(8,5);activity=torch.randn(8,17,3)*.1
    old=SignedActivitySharedDecoder(basis,3,8);old.calibrate(coeff,activity)
    new=ProgramSharedDecoder.expand(old)
    field=torch.randn(8,17);field/=field.square().mean(1,keepdim=True).sqrt()
    joined=torch.cat((activity,field[...,None]),-1)
    torch.testing.assert_close(new(coeff,joined),old(coeff,activity),rtol=2e-5,atol=2e-6)
    with torch.no_grad():new.activity_gain[-1]=1.
    new.constrain()
    off=joined.clone();off[:,:,-1]=0
    diff=(new(coeff,joined)-new(coeff,off)).square().mean(1).sqrt()/new.response_rms
    assert float(diff.max())<.2501
    # Check trainability inside the bound separately from its saturated limit.
    with torch.no_grad():new.activity_gain[-1]=.5
    new(coeff,joined).square().mean().backward()
    assert new.activity_gain.grad[-1].abs()>0


def test_expansion_preserves_adam_history():
    old=torch.nn.Parameter(torch.ones(2,3));opt=torch.optim.Adam([old]);old.sum().backward();opt.step()
    moment=opt.state[old]['exp_avg'].clone();step=opt.state[old]['step'].clone()
    new=torch.nn.Parameter(torch.ones(2,4));replace_optimizer_parameter(opt,old,new)
    torch.testing.assert_close(opt.state[new]['exp_avg'][:,:3],moment)
    assert torch.equal(opt.state[new]['exp_avg'][:,-1],torch.zeros(2))
    assert torch.equal(opt.state[new]['step'],step)


def test_batched_routes_preserve_values_gradients_and_interventions():
    torch.manual_seed(88);base=MechanismActivity(toy(),device='cpu');base.execution='fused'
    p=ProcessPrograms(base,toy(),2)
    with torch.no_grad():p.U.normal_(0,.2);p.V.normal_(0,.2)
    q=torch.tensor([0,1]);parameters=list(p.parameters())
    left=p(q);gl=torch.autograd.grad(left.square().sum(),parameters,allow_unused=True)
    p.execution='batched';right=p(q);gr=torch.autograd.grad(right.square().sum(),parameters,allow_unused=True)
    torch.testing.assert_close(left,right,rtol=1e-6,atol=1e-7)
    for a,b in zip(gl,gr):
        assert (a is None)==(b is None)
        if a is not None:torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)
    for terminal,program,depth in ((False,True,None),(True,False,None),(True,True,0)):
        base.enabled=terminal;p.program_enabled=program;p.program_depth=depth
        p.execution='separate';a=p(q);p.execution='batched';b=p(q)
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_direct_program_is_membership_only_and_terminal_route_can_be_disabled():
    graph=toy();base=MechanismActivity(graph,device='cpu');base.execution='fused'
    p=ProcessPrograms(base,graph,2);p.program_depth=0;base.enabled=False
    with torch.no_grad():p.U.fill_(.2);p.V.fill_(.3)
    q=torch.tensor([0,1])
    expected=p.pool_states(base.process_seed(q).tanh())
    torch.testing.assert_close(p.activities(q),expected,rtol=0,atol=0)
    value=p(q)
    assert torch.equal(value[:,:,:-1],torch.zeros_like(value[:,:,:-1]))
    grad=torch.autograd.grad(value[:,:,-1].square().sum(),
        [p.U,p.V,base.relation_logits,base.propagation_logit,base.output_logits],allow_unused=True)
    assert grad[0].abs().sum()>0 and grad[1].abs().sum()>0
    assert all(g is None for g in grad[2:])
