import torch

from rico.domain.archive.mechanism_channel_audit import channel_predictions, decode_hidden
from rico.domain.archive.shared_mechanism_decoder import SharedMechanismDecoder


def test_cached_interventions_match_full_nonlinear_forward():
    torch.manual_seed(6123)
    coefficients=torch.randn(5,7)
    activity=torch.randn(5,23,3)
    activity[0,:,1]=0  # Coverage must remain unchanged by a target shuffle.
    head=SharedMechanismDecoder(torch.randn(23,7),3,width=8)
    with torch.no_grad():
        head.factor_scale.fill_(.7);head.activity_scale.fill_(1.3);head.output_scale.fill_(2.)
    permutation=torch.randperm(23)
    cached={name:prediction for names,values in channel_predictions(head,coefficients,activity,permutation)
            for name,prediction in zip(names,values)}
    direct={'full':activity,'off':torch.zeros_like(activity)}
    for c in range(3):
        drop=activity.clone();drop[:,:,c]=0
        only=torch.zeros_like(activity);only[:,:,c]=activity[:,:,c]
        only_shuffled=torch.zeros_like(activity);only_shuffled[:,:,c]=activity[:,permutation,c]
        shuffle=activity.clone();shuffle[:,:,c]=activity[:,permutation,c]
        direct.update({f'drop_{c}':drop,f'only_{c}':only,f'only_shuffled_{c}':only_shuffled,f'shuffle_{c}':shuffle})
        torch.testing.assert_close(shuffle.square().sum(1),activity.square().sum(1))
        assert torch.equal((shuffle!=0).sum(1),(activity!=0).sum(1))
    assert cached.keys()==direct.keys()
    for name,value in direct.items():
        torch.testing.assert_close(cached[name],head(coefficients,value),rtol=2e-5,atol=2e-6)


def test_signed_gain_curve_and_autograd_match_direct_forward():
    torch.manual_seed(53)
    co=torch.randn(5,7);activity=torch.randn(5,23,3)
    head=SharedMechanismDecoder(torch.randn(23,7),3,width=8)
    for p in head.parameters():p.requires_grad_(False)
    base=torch.nn.functional.linear(2*co[:,None,:]*head.basis[None]*head.factor_scale,head.input.weight[:,:7])
    values=activity*head.activity_scale;permutation=torch.randperm(23)
    gains=torch.tensor([-1.,-.25,0.,.25,1.],requires_grad=True)
    for c in range(3):
        for perm in (torch.arange(23),permutation):
            h=base+gains[:,None,None,None]*values[:,perm,c,None]*head.input.weight[:,7+c]
            cached=decode_hidden(head,h)
            direct=[]
            for g in gains:
                ac=torch.zeros_like(activity);ac[:,:,c]=g*activity[:,perm,c]
                direct.append(head(co,ac))
            direct=torch.stack(direct)
            torch.testing.assert_close(cached,direct,rtol=2e-5,atol=2e-6)
            dg=torch.autograd.grad(direct.square().mean(),gains,retain_graph=True)[0]
            cg=torch.autograd.grad(cached.square().mean(),gains)[0]
            torch.testing.assert_close(cg,dg,rtol=2e-5,atol=2e-6)
