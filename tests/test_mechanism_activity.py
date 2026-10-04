import numpy as np
import torch

from rico.domain.archive.mechanism_activity import MechanismActivity, JointGeneReadout


def toy():
    return dict(state_ids=np.array(['g0','g1','complex','process','RNA_controller']),
        hgnc_ids=np.array(['g0','g1']),output_genes=np.array(['rna0','rna1']),
        query_gene_nodes=np.array([0,1]),stress_nodes=np.array([],np.int64),stress_required_gene=np.array([],np.int64),
        seed_query=np.array([0,1]),seed_node=np.array([3,3]),seed_role=np.array([0,0]),seed_value=np.ones(2,np.float32),
        process_group=np.array([-1,-1,-1,0,-1]),
        relation_names=np.array(['complex_required_component','product_state_to_activity_unknown']),
        edge_0_index=np.array([[0,1],[2,2]]),edge_0_weight=np.ones(2,np.float32),
        edge_1_index=np.array([[3],[4]]),edge_1_weight=np.ones(1,np.float32),
        output_relations=np.array(['RNA_process_target_unknown']),
        output_0_index=np.array([[4],[1]]),output_0_weight=np.ones(1,np.float32))


def test_RNA_route_direction_and_learnable_unknown_effect():
    m=MechanismActivity(toy(),device='cpu');queries=torch.tensor([0,1])
    y=m.raw_outputs(queries);assert y[:,1].abs().min()>0
    assert torch.equal(y[:,0],torch.zeros_like(y[:,0]))
    cut=m.raw_outputs(queries,disabled_relations=('product_state_to_activity_unknown',))
    assert torch.equal(cut,torch.zeros_like(cut))
    grads=torch.autograd.grad(y.square().sum(),[m.relation_logits,m.process_source_logits,m.output_logits])
    assert all(g.abs().max()>0 for g in grads)


def test_required_components_and_matched_target_null():
    m=MechanismActivity(toy(),device='cpu');queries=torch.tensor([0,1])
    s=m.states(queries);torch.testing.assert_close(s[0,2],s[1,2])
    m.calibrate(queries);a=m(queries);m.shuffled=True;b=m(queries)
    torch.testing.assert_close(a.square().sum(1),b.square().sum(1))
    assert torch.equal(a.ne(0).any(1),b.ne(0).any(1))


def test_shared_expression_readout_replay_and_joint_gradients():
    readout=JointGeneReadout(2,.3,device='cpu')
    base=torch.randn(4,7,requires_grad=True);features=torch.zeros(4,7,2)
    torch.testing.assert_close(readout(base,features),base,rtol=1e-6,atol=3e-7)
    features=torch.randn(4,7,2,requires_grad=True)
    loss=readout(base,features).square().mean();loss.backward()
    assert base.grad.abs().sum()>0 and features.grad.abs().sum()>0
    with torch.no_grad():readout.input.weight.add_(1);readout.output.weight.add_(1)
    readout.constrain()
    assert float((readout.input.weight-readout.initial_input).norm())<.100001
    assert float((readout.output.weight-readout.initial_output).norm())<.100001


def test_disconnected_channel_keeps_finite_gradients():
    graph=toy();graph['seed_query']=np.array([0]);graph['seed_node']=np.array([3])
    graph['seed_role']=np.array([0]);graph['seed_value']=np.ones(1,np.float32)
    m=MechanismActivity(graph,device='cpu');y=m(torch.tensor([0,1]))
    assert torch.equal(y[1],torch.zeros_like(y[1]))
    y.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_vectorized_activity_matches_sparse_reference_values_and_gradients():
    graph=toy()
    graph['relation_names']=np.array(list(graph['relation_names'])+['signal_positive','signal_negative'])
    graph['edge_2_index']=np.array([[2,3],[3,4]]);graph['edge_2_weight']=np.array([.7,.2],np.float32)
    graph['edge_3_index']=np.array([[4],[3]]);graph['edge_3_weight']=np.array([.9],np.float32)
    m=MechanismActivity(graph,device='cpu');q=torch.tensor([0,1])
    params=[m.relation_logits,m.seed_logits,m.propagation_logit,m.process_source_logits]
    a=m.states(q);ga=torch.autograd.grad(a.square().sum(),params)
    m.execution='reference';b=m.states(q);gb=torch.autograd.grad(b.square().sum(),params)
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    for x,y in zip(ga,gb):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-7)


def test_observer_preserves_values_gradients_and_each_depth():
    model=MechanismActivity(toy(),device='cpu');model.execution='fused'
    q=torch.tensor([0,1]);seed=model.process_seed(q);seen={}
    reference=model.states(q,seed=seed,depth=4)
    observed=model.states(q,seed=seed,depth=4,observer=lambda k,h:seen.setdefault(k,h))
    torch.testing.assert_close(observed,reference,rtol=0,atol=0)
    parameters=[model.relation_logits,model.seed_logits,model.propagation_logit,model.process_source_logits]
    a=torch.autograd.grad(observed.square().sum(),parameters,retain_graph=True)
    b=torch.autograd.grad(reference.square().sum(),parameters,retain_graph=True)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
    for depth in (0,1,2,4):
        torch.testing.assert_close(seen[depth],model.states(q,seed=seed,depth=depth),rtol=0,atol=0)
