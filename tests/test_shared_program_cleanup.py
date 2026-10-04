"""Behavioral tests for the clean predictor and experimental branch points."""
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from rico.domain.shared_program.decoder import FixedBasisDecoder
from rico.domain.shared_program.programs import ProcessProgramEncoder, DirectActivities
from rico.domain.shared_program.query import RetrievalQuery
from rico.domain.shared_program.context import configure_context, gene_context
from rico.domain.shared_program.stopping import stop_reason


def graph_fixture():
    return dict(state_ids=np.array(['g','p1','p2','p3']),process_ids=np.array(['p1','p2','p3']),
        process_group=np.array([-1,0,1,-1]),hgnc_ids=np.array(['g','q']),
        seed_query=np.array([0,0,1]),seed_node=np.array([1,3,2]),
        seed_role=np.array([0,2,1]),seed_value=np.ones(3,np.float32),relation_names=np.array(['positive']),
        edge_0_index=np.array([[1,2],[3,3]]),edge_0_weight=np.ones(2,np.float32))


def basis():
    return torch.linalg.qr(torch.randn(50,16)).Q


def test_decoder_initializes_from_response_inputs_and_has_fixed_basis():
    torch.manual_seed(44)
    d=basis();c=torch.randn(6,16)*.1
    head=FixedBasisDecoder(d,1,width=12)
    receipt=head.initialize(c)
    p=torch.zeros(6,50,1)
    torch.testing.assert_close(head(c,p),2*c@d.T,atol=2e-6,rtol=2e-4)
    assert receipt['terminal_channels']==0
    assert 'basis' in dict(head.named_buffers()) and 'basis' not in dict(head.named_parameters())
    assert head.input.in_features==17
    head.activity_gain.data.fill_(.3)
    c.requires_grad_();p=torch.randn_like(p,requires_grad=True)
    head(c,p).square().mean().backward()
    assert c.grad.abs().sum()>0 and p.grad.abs().sum()>0
    assert head.basis.grad is None
    head.constrain()
    assert head.geometry()['max_factor_gain_error']<2e-5


@pytest.mark.parametrize('fields',[1,8])
def test_programs_use_process_memberships_without_terminal_routes(fields):
    g=graph_fixture();d=basis();p=ProcessProgramEncoder(g,d,8,fields=fields)
    p.U.data.normal_();p.A.data.normal_();p.constrain()
    q=torch.tensor([0,1]);output=p(q)
    assert output.shape==(2,50,fields)
    assert output.square().mean(1).sqrt().max()<=1.000001
    output.square().sum().backward()
    assert p.activities_encoder.seed_logits.grad.abs().sum()>0
    assert p.U.grad.abs().sum()>0 and p.A.grad.abs().sum()>0
    assert not any('terminal' in k or 'output_logits' in k for k in p.state_dict())


def test_shared_fallback_learns_from_supported_processes():
    p=ProcessProgramEncoder(graph_fixture(),basis(),8,fallback='evidence_shared')
    q=torch.tensor([1])  # only supported process p2 is seeded
    p.coefficients(q).sum().backward()
    assert p.fallback_map[-1].weight.grad.abs().sum()>0
    assert not torch.equal(p.descriptors[0],p.descriptors[-1])


def test_query_projection_replaces_singleton_router():
    m=RetrievalQuery(10,16,8);x=torch.randn(4,10)
    projected=torch.nn.functional.normalize(m.query_projection(m.body(x)),dim=1)
    previous=torch.nn.functional.normalize(torch.ones(4,1)*projected,dim=1)
    torch.testing.assert_close(m(x),previous)
    assert set(dict(m.named_children()))=={'body','query_projection'}


def test_affine_context_can_add_new_gene_coordinates():
    layer=SimpleNamespace(gate=torch.zeros(12,128),regulatory_share_logit=torch.nn.Parameter(torch.zeros(())),
        self_projection=torch.nn.Identity(),mix_logit=torch.tensor(0.))
    core=SimpleNamespace(layers=[layer]);configure_context(core,'affine')
    target=torch.zeros(2,64);target[:,0]=1
    message=torch.randn(2,12,64);present=torch.zeros(2,12,dtype=torch.bool);present[:,8:]=True
    e=torch.zeros(2,8);r=torch.ones(2,4)/4;gene=torch.ones(2,dtype=torch.bool)
    torch.testing.assert_close(gene_context(layer,target,message,present,e,r,target,gene),target)
    layer.context_shift.data.fill_(.1)
    out=gene_context(layer,target,message,present,e,r,target,gene)
    assert out[:,1:].abs().sum()>0


def test_early_termination_requires_matched_persistent_negative_evidence():
    recipe=SimpleNamespace(minimum_passes=16,negative_margin=.003,plateau_patience=8,reference_curve=(.62,)*32)
    assert stop_reason([.60]*15,recipe) is None
    assert stop_reason([.60]*16,recipe).startswith('negative_branch')
    assert stop_reason([.60+.001*i for i in range(16)],recipe) is None
    assert stop_reason([.62]*16,recipe)=='tune_plateau'


def test_direct_and_propagated_states_match_existing_dynamics():
    from rico.domain.archive.mechanism_activity import MechanismActivity
    from rico.domain.shared_program.archive.propagation import PropagatedActivities
    g=graph_fixture()
    g['relation_names']=np.array(['positive','complex_required_component'])
    g['edge_1_index']=np.empty((2,0),dtype=np.int64)
    g['edge_1_weight']=np.empty(0,dtype=np.float32)
    g.update(output_genes=np.array(['a','b']),output_relations=np.array(['curated_signed_positive']),
        query_gene_nodes=np.array([0,0]),stress_nodes=np.array([],dtype=np.int64),
        stress_required_gene=np.array([],dtype=np.int64),output_0_index=np.array([[1],[0]]),
        output_0_weight=np.ones(1,np.float32))
    old=MechanismActivity(g,'cpu');new=PropagatedActivities(g,'cpu');direct=DirectActivities(g,'cpu')
    q=torch.tensor([0,1])
    torch.testing.assert_close(direct(q),old.states(q,seed=old.process_seed(q),depth=0))
    torch.testing.assert_close(new.states(q,seed=new.process_seed(q),depth=12),
                               old.states(q,seed=old.process_seed(q),depth=12))
    assert not any('terminal' in k or 'output_logits' in k for k in new.state_dict())


def test_vector_decoder_starts_at_same_function_as_scalar_decoder():
    torch.manual_seed(231)
    d=basis();c=torch.randn(5,16)*.1
    a,b=FixedBasisDecoder(d,1,12),FixedBasisDecoder(d,9,12)
    a.initialize(c);b.initialize(c)
    a.activity_gain.data[0]=.2;b.activity_gain.data[0]=.2
    field=torch.randn(5,50,1)
    vector=torch.cat((field,torch.randn(5,50,8)),2)
    torch.testing.assert_close(a(c,field),b(c,vector))
    b(c,vector).square().mean().backward()
    assert b.activity_gain.grad[1:].abs().sum()>0


def test_no_old_basis_or_terminal_imports_in_active_model():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]/'src/rico/domain/shared_program'
    for name in ('model.py','programs.py','decoder.py','objective.py','training.py'):
        text=(root/name).read_text()
        for retired in ('MechanismActivity','SignedActivitySharedDecoder','AdaptiveProgramDecoder','FinalPrograms','DirectMILStudent'):
            assert retired not in text


def test_full_clean_constructor_optimizer_and_reload_cpu():
    from rico.domain.shared_program.model import construct_model, optimizers, predict_split
    from rico.domain.shared_program.architecture import Architecture
    from rico.domain.resident_regulatory_graph import packed_edges
    torch.manual_seed(601)
    d=torch.linalg.qr(torch.randn(160,128)).Q
    empty=torch.empty(0,dtype=torch.long)
    class Episodes:
        gene_count=2
        values=torch.randn(2,64)
        roots={'fit':torch.tensor([0,1])}
        regulatory=dict(profiles=torch.randn(1,317,16),element_profiles=torch.randn(1,317,16),
            occupancy_profiles=torch.randn(1,51),context_occupancy_profiles=torch.randn(1,48),
            measured=torch.zeros(1,4),availability=torch.ones(1),region_log_length=torch.zeros(1),
            edge_features=torch.zeros(1,6),occupancy_region=np.array([0]),edge_regions=np.array([0]),
            edge_genes=np.array([0]),hgnc_ids=np.array(['g','q']))
        def prepare(self,q,hidden=None):
            n=len(q)
            edges=[(empty,empty,torch.empty(0),empty) for _ in range(12)]
            packed=packed_edges(edges,n,n)
            return dict(seed=self.values[1-q],text=torch.zeros(n,64),nodes=q,owner=torch.arange(n),
                first=torch.arange(n),root_first=torch.arange(n),region_positions=empty,
                packed_edges=[packed,packed])
    ep=Episodes();features=torch.randn(2,176);g=graph_fixture();g['output_genes']=np.array([str(i) for i in range(160)])
    env=SimpleNamespace(context=dict(decoder=d,student_features={'fit':features},memory=torch.randn(2,128)),
        episodes=ep,keys=torch.nn.functional.normalize(torch.randn(2,128),dim=1),mechanism_graph=g,
        targets={'fit':torch.randn(2,160)},shifts={'fit':torch.zeros(2,160)},offsets={'fit':0})
    g.update(output_hgnc=np.array(['g','q']+[str(i) for i in range(158)]),
        output_relations=np.array(['curated_signed_positive','curated_signed_negative','curated_unsigned']),
        query_gene_nodes=np.array([0,0]),stress_nodes=np.array([],dtype=np.int64),
        stress_required_gene=np.array([],dtype=np.int64))
    g['relation_names']=np.array(['positive','complex_required_component'])
    g['edge_1_index']=np.empty((2,0),dtype=np.int64);g['edge_1_weight']=np.empty(0,np.float32)
    for k in range(3):
        g[f'output_{k}_index']=np.array([[1],[0]])
        g[f'output_{k}_weight']=np.ones(1,np.float32)
    data=SimpleNamespace(interaction_scalar=4.)
    model,receipt=construct_model(data,env,123460)
    assert receipt['terminal_channels_constructed']==0
    optimizers(model)  # verifies exact trainable-parameter coverage
    first=predict_split(model,env,'fit')
    restored,_=construct_model(data,env,123460)
    restored.load_state_dict(model.state_dict(),strict=True)
    torch.testing.assert_close(first,predict_split(restored,env,'fit'),rtol=0,atol=0)
    rich,_=construct_model(data,env,123460,architecture=Architecture(program_fields=33))
    torch.testing.assert_close(first,predict_split(rich,env,'fit'),rtol=1e-5,atol=1e-6)

    for architecture in (Architecture(ag_context='off'),
            Architecture(ag_context='affine'),Architecture(loading_conditioner='zero'),
            Architecture(loading_conditioner='real'),
            Architecture(process_fallback='evidence_shared'),Architecture(program_enabled=False),
            Architecture(heterograph_enabled=False)):
        candidate,_=construct_model(data,env,123460,architecture=architecture)
        optimizers(candidate)
        prediction=predict_split(candidate,env,'fit')
        assert torch.isfinite(prediction).all()
        candidate.load_state_dict(candidate.state_dict(),strict=True)

    with pytest.raises(ValueError,match='no informative moved genes'):
        construct_model(data,env,123460,architecture=Architecture(loading_conditioner='shuffled'))


def test_legacy_initialization_is_rejected():
    from rico.domain.shared_program.architecture import Architecture
    from rico.stages.shared_program import SharedProgramTrainConfig
    with pytest.raises(ValueError, match='Only clean'):
        Architecture(initialization='terminal_reference').validate()
    with pytest.raises(ValueError):
        SharedProgramTrainConfig(initialization='terminal_reference')
