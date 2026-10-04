import copy
import torch
from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_process_programs import ProcessPrograms, ProgramSharedDecoder, replace_optimizer_parameter
from rico.domain.archive.connected_routing_readout import CalibratedSelectiveRouter, ConnectedRoutingReadout, ConnectedProgramDecoder
from test_mechanism_activity import toy


def build():
    torch.manual_seed(48);g=toy();b=MechanismActivity(g,device='cpu');b.execution='fused'
    p=ProcessPrograms(b,g,2)
    with torch.no_grad():p.U.fill_(.2);p.V.fill_(.3)
    r=CalibratedSelectiveRouter(g,device='cpu',mode='entmax15');c=ConnectedRoutingReadout(r,2)
    with torch.no_grad():c.W[4].fill_(.2)
    return p,c


def test_previously_excluded_state_reaches_shared_field():
    p,c=build();q=torch.tensor([0,1]);seed=p.base.process_seed(q)
    assert 4 not in p.process_nodes
    delta=c.contrast(p.base,q,seed)
    assert delta[:,4].abs().min()>0 and delta[:,p.process_nodes].abs().max()==0
    field=c(p.base,q,seed,p.V);assert field.abs().min()>0
    grad=torch.autograd.grad(field.sum(),[c.W,p.V,c.router.query.weight,c.router.key.weight,c.router.null_bias])
    assert all(g.norm()>0 for g in grad)


def test_null_suppression_survives_readout_and_fixed_scaling():
    p,c=build();q=torch.tensor([0,1]);seed=p.base.process_seed(q);values=[]
    for null in (-1.,0.,1.,20.):
        with torch.no_grad():c.router.null_bias.fill_(null)
        values.append(float(c(p.base,q,seed,p.V).detach().norm()))
    assert values[0]>values[1]>values[2]>values[3]==0
    c.depth=0
    assert torch.equal(c(p.base,q,seed,p.V),torch.zeros(2,2))


def test_original_channels_and_plain_state_dict_remain_compatible():
    p,c=build();state=copy.deepcopy(p.state_dict());q=torch.tensor([0,1]);old=p(q)
    p.connected_readout=c;p.outputs=(*p.outputs,'optional_transmission_program')
    new=p(q);torch.testing.assert_close(new[:,:,:-1],old,rtol=0,atol=0)
    assert new[:,:,-1].abs().min()>0
    p.enabled=False;assert p(q).shape==new.shape and p(q).count_nonzero()==0
    p.connected_readout=None;p.load_state_dict(state,strict=True)


def test_decoder_expansion_keeps_both_old_budgets_and_adam_state():
    torch.manual_seed(43);basis=torch.randn(19,5);co=torch.randn(7,5);a=torch.randn(7,19,4)*.1
    old=ProgramSharedDecoder(basis,4,8);old.calibrate(co,a)
    with torch.no_grad():old.activity_gain[-1]=.8
    opt=torch.optim.Adam([old.input.weight,old.activity_gain]);old(co,a).square().mean().backward();opt.step()
    head=ConnectedProgramDecoder.expand(old)
    for name in ('input.weight','activity_gain'):
        original=dict(old.named_parameters())[name];replacement=dict(head.named_parameters())[name]
        before=opt.state[original]['exp_avg'].clone();replace_optimizer_parameter(opt,original,replacement)
        torch.testing.assert_close(opt.state[replacement]['exp_avg'][tuple(slice(0,n) for n in before.shape)],before)
    field=torch.randn(7,19);field/=field.square().mean(1,keepdim=True).sqrt()
    joined=torch.cat((a,field[:,:,None]),-1)
    torch.testing.assert_close(head(co,joined),old(co,a),rtol=2e-5,atol=2e-6)
    with torch.no_grad():head.activity_gain[-1]=1
    off=joined.clone();off[:,:,-1]=0
    assert ((head(co,joined)-head(co,off)).square().mean(1).sqrt()/head.response_rms).max()<.2501


def test_calibrated_gate_has_exact_zeros_and_analytic_null_gradient():
    from test_selective_process_routing import graph
    g=graph();b=MechanismActivity(g,device='cpu');r=CalibratedSelectiveRouter(g,device='cpu',mode='entmax15')
    q=torch.tensor([0,1]);seed=b.process_seed(q)
    with torch.no_grad():
        logits=r.edge_logits(seed);mx=logits.new_full((len(q),r.n_pools),-torch.inf)
        mx.scatter_reduce_(1,r.pool[None].expand(len(q),-1),logits,reduce='amax')
        r.pool_reference.copy_(mx.mean(0));r.inverse_temperature.fill_(100)
    p,p0=r.probabilities(seed)
    assert (p==0).any() and (p>0).any() and (p0>0).any()
    grad=torch.autograd.grad((p*torch.arange(1,p.shape[1]+1)).sum(),r.null_bias)[0]
    assert grad.norm()>0 and torch.isfinite(grad).all()
