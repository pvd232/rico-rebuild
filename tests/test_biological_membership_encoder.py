"""Membership gradients, strict replay and withheld-response boundaries."""
from types import SimpleNamespace
import copy
import torch
from rico.domain.shared_program.biological import (
    MembershipEncoder, TYPES, LEGACY_KEYS, proxy_pack, teacher_identity,
    replace_family_dependencies, validate_inputs,
)


def fixture():
    torch.manual_seed(113)
    n=25
    roots={'fit':torch.arange(20),'tune':torch.arange(20,23),'hold':torch.arange(23,25)}
    memberships={name:dict(values=(torch.rand(n,9+i*3)>.7).float(),terms=[])
                 for i,name in enumerate(TYPES)}
    genes=['HGNC:'+str(i) for i in range(n)]
    inputs=dict(schema_version=1,memberships=memberships,catalog_to_gene=torch.arange(n),gene_hgnc_ids=genes,
        control_targets={s:torch.rand(len(roots[s]),64).softmax(1) for s in ('fit','tune')},
        observed_control_fit=torch.randn(20,20),cluster_decoder=torch.randn(64,20))
    ep=SimpleNamespace(gene_count=n,n=20,roots=roots,regulatory={'hgnc_ids':genes},
        row=torch.cat((torch.arange(20),torch.full((5,),-1))),values=torch.randn(20,64),text=torch.randn(n,64))
    data=SimpleNamespace(episodes=ep,split_rows=roots,identity=torch.randn(n,176),
        response_deltas=torch.randn(20,10),fit_truth=torch.randn(20,10))
    return inputs,data


def test_typed_messages_receive_gradients_and_reload_exactly():
    inputs,_=fixture();model=MembershipEncoder(inputs,seed=17)
    target=torch.randn(25,64);value=model();(value-target).square().mean().backward()
    for name in TYPES:
        assert torch.isfinite(model.messages[name].weight.grad).all()
        assert model.messages[name].weight.grad.abs().sum()>0
    restored=MembershipEncoder(inputs,seed=999);restored.load_state_dict(model.state_dict(),strict=True)
    assert torch.equal(value,restored())
    # Inputs are buffers; no gene ID embedding or per-gene learned parameter.
    assert all(p.shape[0]!=25 for p in model.parameters())


def test_shuffled_control_preserves_all_incidence_column_counts():
    inputs,_=fixture();model=MembershipEncoder(inputs,seed=17,shuffled=True)
    assert not torch.equal(model.permutation,torch.arange(25))
    for name in TYPES:
        before=inputs['memberships'][name]['values']
        after=getattr(model,name+'_incidence')
        assert torch.equal((after>0).sum(0),(before>0).sum(0))
        torch.testing.assert_close(after,before[model.permutation]/before[model.permutation].sum(1,keepdim=True).clamp_min(1))


def test_proxy_excludes_query_and_hidden_responses_but_has_membership_gradients():
    inputs,data=fixture();ep=data.episodes;encoder=MembershipEncoder(inputs,seed=17)
    value=encoder();ep.similarity=value@value[ep.roots['fit']].T
    ep.biological_top={None:ep.similarity.topk(17,dim=-1)}
    hidden=torch.zeros(20,dtype=torch.bool);hidden[:3]=True
    roots=torch.tensor([0]);pack={'nodes':torch.tensor([0,1,3,20]),'owner':torch.zeros(4,dtype=torch.long)}
    out=proxy_pack(ep,pack,roots,hidden)
    out['seed'].square().sum().backward()
    assert encoder.messages['go'].weight.grad.abs().sum()>0
    # Query and withheld donor values cannot change either proxies or observations.
    before=out['seed'].detach().clone();ep.values[:3].add_(100000.)
    after=proxy_pack(ep,pack,roots,hidden)['seed']
    assert torch.equal(before,after)
    # Available FIT observations remain exact.
    assert torch.equal(after[2],ep.values[3])


def test_teacher_reads_live_memberships_not_old_family_columns():
    inputs,_=fixture();model=SimpleNamespace(biological=MembershipEncoder(inputs,seed=17),biological_fit_rows=torch.arange(20))
    fit={'identity':torch.randn(20,240)};rows=torch.tensor([0,7,19])
    expected=teacher_identity(model,fit,rows)
    fit['identity'][:,:64]=float('nan')
    actual=teacher_identity(model,fit,rows)
    assert torch.equal(expected,actual)
    actual.sum().backward()
    assert model.biological.fusion[0].weight.grad is not None


def test_control_is_fresh_and_poisoned_legacy_state_cannot_affect_it():
    inputs,data=fixture()
    state={key:torch.full((2,2),float('nan')) for key in LEGACY_KEYS}
    state['basis']=torch.randn(10,4)
    clean=replace_family_dependencies(data,state,inputs,seed=29,control_epochs=3)
    assert not any(k in clean for k in LEGACY_KEYS if k not in ('control','shift'))
    assert torch.isfinite(data.identity).all() and torch.count_nonzero(data.identity[:,:64])==0
    assert all(torch.isfinite(v).all() for v in clean['control'].values())
    assert all(torch.isfinite(v).all() for v in clean['shift'].values())
    assert 'control_targets' not in clean['biological_inputs']
    # The unknown prior response-fitted Family64 coordinates never enter the fit.
    _,other=fixture()
    replay=replace_family_dependencies(other,dict(state,family=torch.randn(25,64)),inputs,seed=29,control_epochs=3)
    for split in clean['shift']:assert torch.equal(clean['shift'][split],replay['shift'][split])


def test_explicit_axes_reject_wrong_gene_permutation():
    inputs,data=fixture();bad=copy.deepcopy(inputs);bad['catalog_to_gene']=torch.arange(24,-1,-1)
    try:validate_inputs(data,bad)
    except AssertionError:pass
    else:raise AssertionError('Misaligned gene axis was accepted')
