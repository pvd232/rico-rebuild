"""Exact checkpoint interventions, reusing the decoder's affine input map."""
import torch
from torch.nn import functional as F


def decode_hidden(head, hidden):
    paired=torch.cat((F.silu(hidden),F.silu(-hidden)),-1)
    return head.output_scale*head.output(paired).squeeze(-1)


def channel_predictions(head, coefficients, activity, permutation):
    """Yield names and [intervention, query, gene] predictions.

    Only terminal activity inputs change. The backbone, upstream activities,
    nonlinear decoder and all learned weights are held fixed. The same target
    permutation preserves each query/channel's input norm and support count.
    Four interventions per channel are evaluated together on the device.
    """
    n=head.basis.shape[1]
    weight=head.effective_weight() if hasattr(head,'effective_weight') else head.input.weight
    factors=2*coefficients[:,None,:]*head.basis[None]*head.factor_scale
    base=F.linear(factors,weight[:,:n])
    values=activity*head.activity_scale
    full=base+F.linear(values,weight[:,n:])
    yield ('full','off'),decode_hidden(head,torch.stack((full,base)))
    for channel in range(activity.shape[-1]):
        column=weight[:,n+channel]
        contribution=values[:,:,channel,None]*column
        shuffled=values[:,permutation,channel,None]*column
        hidden=torch.stack((full-contribution,base+contribution,
                            base+shuffled,full-contribution+shuffled))
        yield tuple(f'{kind}_{channel}' for kind in ('drop','only','only_shuffled','shuffle')),decode_hidden(head,hidden)
