import copy
import numpy as np
import torch
from rico.domain.archive.mechanism_activity import MechanismActivity
from rico.domain.archive.shared_process_programs import ProcessPrograms
from rico.domain.archive.selective_process_routing import SelectiveProcessRouter, segmented_probabilities, segment_sum
from test_mechanism_activity import toy


def graph():
    g=toy()
    g['relation_names']=np.array(list(g['relation_names'])+['omnipath_signaling_positive','product_to_input_unknown'])
    g['edge_2_index']=np.array([[4,2,3],[3,3,4]])
    g['edge_2_weight']=np.array([.8,.2,1.],np.float32)
    g['edge_3_index']=np.array([[2],[3]]);g['edge_3_weight']=np.ones(1,np.float32)
    return g


def entmax_reference(x):
    # Independent dense sorting solution of sum_i(max(x_i/2-tau,0)^2)=1.
    z=(x-x.max(-1,keepdim=True).values)/2
    ordered=z.sort(-1,descending=True).values
    k=torch.arange(1,x.shape[-1]+1,device=x.device,dtype=x.dtype)
    sums=ordered.cumsum(-1);squares=ordered.square().cumsum(-1)
    tau=sums/k-((1-squares+sums.square()/k)/k).clamp_min(0).sqrt()
    support=(tau<=ordered).sum(-1,keepdim=True)
    threshold=tau.gather(-1,support-1)
    return (z-threshold).clamp_min(0).square()


def test_segmented_values_and_gradients_against_dense_reference():
    torch.manual_seed(543)
    index=torch.tensor([0,1,0,2,1,1,2,2,2]);weight=torch.randn(3,9,dtype=torch.double)
    for mode in ('softmax','entmax15'):
        x=torch.randn(3,9,dtype=torch.double,requires_grad=True)
        actual=segmented_probabilities(x,index,3,mode)
        expected=torch.zeros_like(x)
        for k in range(3):
            part=x[:,index==k]
            expected[:,index==k]=part.softmax(-1) if mode=='softmax' else entmax_reference(part)
        torch.testing.assert_close(actual,expected,rtol=2e-10,atol=2e-12)
        ga=torch.autograd.grad((actual*weight).sum(),x,retain_graph=True)[0]
        gb=torch.autograd.grad((expected*weight).sum(),x)[0]
        torch.testing.assert_close(ga,gb,rtol=2e-8,atol=2e-10)
        torch.testing.assert_close(segment_sum(actual,index,3),torch.ones(3,3,dtype=x.dtype),atol=2e-12,rtol=2e-12)
    assert torch.autograd.gradcheck(lambda z:segmented_probabilities(z,index,3,'entmax15'),(x.detach().requires_grad_(),))


def test_null_limits_and_weak_coefficient_survives_single_edge():
    h=torch.tensor([[-.6]]);b=.02;budget=.3
    value=[]
    for null_logit in (-1.,0.,1.,10.):
        p=segmented_probabilities(torch.tensor([[0.,null_logit]]),torch.tensor([0,0]),1,'entmax15')
        value.append(float((budget*p[:,:1]*b*h).abs()))
    assert value[0]>value[1]>value[2]>value[3]==0
    assert value[0]<=budget*b*.6


def test_router_vectorized_rollout_matches_explicit_loop_and_gradients():
    torch.manual_seed(21);g=graph();base=MechanismActivity(g,device='cpu')
    router=SelectiveProcessRouter(g,device='cpu',mode='entmax15')
    q=torch.tensor([0,1]);seed=base.process_seed(q);route=router.prepare(base,seed)
    actual=router.states(base,q,seed,depth=4,route=route)
    state=seed.tanh()
    for _ in range(4):
        incoming=[]
        for v in range(base.n_states):
            terms=[state[:,base.edge_source[e]]*route['keep'][j] for j,e in enumerate(router.kept) if base.edge_target[e]==v]
            terms += [state[:,router.source[j]]*route['routed'][:,j] for j in range(router.n_edges) if router.target[j]==v]
            ordinary=sum(terms,state[:,v]*0)
            required=base.component_source[base.component_target==v]
            component=torch.cat((state[:,required],state[:,v:v+1]*0),1).min(1).values
            incoming.append(ordinary+.5*component)
        state=(seed+.8*base.propagation_logit.sigmoid()*torch.stack(incoming,1)).tanh()
    torch.testing.assert_close(actual,state,rtol=1e-6,atol=1e-7)
    parameters=list(base.parameters())+list(router.parameters())
    ga=torch.autograd.grad(actual.square().sum(),parameters,allow_unused=True,retain_graph=True)
    gb=torch.autograd.grad(state.square().sum(),parameters,allow_unused=True)
    for a,b in zip(ga,gb):
        assert (a is None)==(b is None)
        if a is not None:torch.testing.assert_close(a,b,rtol=2e-5,atol=1e-7)
    assert float(router.bound(base,route).max())<.8


def test_randomization_preserves_pool_weights_null_and_available_edges():
    g=graph();torch.manual_seed(21);base=MechanismActivity(g,device='cpu')
    router=SelectiveProcessRouter(g,device='cpu',mode='entmax15');seed=base.process_seed(torch.tensor([0,1]))
    p,p0=router.probabilities(seed);router.randomized=True;r,r0=router.probabilities(seed)
    torch.testing.assert_close(p0,r0,atol=0,rtol=0)
    torch.testing.assert_close(segment_sum(p,router.pool,router.n_pools),segment_sum(r,router.pool,router.n_pools))
    torch.testing.assert_close(p.sort(-1).values,r.sort(-1).values,rtol=0,atol=0)
    assert len(router.source)==4
    assert (seed[:,router.source]==0).any()  # Later-active sources stay eligible.
    assert 'product_to_input_unknown' in router.receipt['retained_relations']


def test_required_operator_stress_masks_and_signs_are_preserved():
    g=graph();g['stress_nodes']=np.array([4]);g['stress_required_gene']=np.array([0])
    base=MechanismActivity(g,device='cpu');router=SelectiveProcessRouter(g,device='cpu')
    q=torch.tensor([0,1]);seed=base.seed(q);route=router.prepare(base,seed)
    state=router.states(base,q,seed,depth=4,route=route)
    assert state[0,4]==0 and state[1,4]!=0
    # Required minima receive the same .5 coefficient and no routing gate.
    assert state[:,2].max()<0
    positive=router.role==base.names.index('omnipath_signaling_positive')
    assert (route['b'][positive]>0).all()
    unknown=router.role==base.names.index('product_state_to_activity_unknown')
    with torch.no_grad():base.relation_logits[base.names.index('product_state_to_activity_unknown')]=-1
    assert (router.coefficients(base)[1][unknown]<0).all()


def test_program_hook_preserves_terminal_behavior_and_plain_checkpoint_loading():
    torch.manual_seed(81);g=graph();base=MechanismActivity(g,device='cpu');base.execution='fused'
    program=ProcessPrograms(base,g,2)
    with torch.no_grad():program.U.normal_();program.V.normal_()
    original=copy.deepcopy(program.state_dict());q=torch.tensor([0,1]);old=program(q)
    program.router=SelectiveProcessRouter(g,device='cpu');program.program_depth=4;program.execution='batched'
    routed=program(q)
    torch.testing.assert_close(old[:,:,:-1],routed[:,:,:-1],atol=0,rtol=0)
    program.program_depth=0
    torch.testing.assert_close(program.activities(q),program.pool_states(base.process_seed(q).tanh()),atol=0,rtol=0)
    program.router=None;program.load_state_dict(original,strict=True)


def test_bound_after_optimizer_updates_and_scorer_gradients():
    torch.manual_seed(109);g=graph();base=MechanismActivity(g,device='cpu')
    router=SelectiveProcessRouter(g,device='cpu',mode='entmax15')
    opt=torch.optim.Adam(list(base.parameters())+list(router.parameters()),lr=.02)
    for _ in range(3):
        seed=base.process_seed(torch.tensor([0,1]));route=router.prepare(base,seed)
        loss=router.states(base,torch.tensor([0,1]),seed,depth=4,route=route).square().sum()
        opt.zero_grad();loss.backward()
        assert router.key.weight.grad.norm()>0 and router.query.weight.grad.norm()>0
        assert router.null_bias.grad.norm()>0
        opt.step()
        check=router.prepare(base,base.process_seed(torch.tensor([0,1])))
        assert router.bound(base,check).max()<.8
        assert check['b'].abs().max()<=1
