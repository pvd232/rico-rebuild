"""Control arm isolating the historical thirteen-channel initialization effect.

Only this explicit experimental constructor builds the retired terminal routes.
The response_only architecture never calls this module.
"""
import torch
from rico.domain.mechanism_activity import MechanismActivity
from rico.domain.shared_mechanism_decoder import SignedActivitySharedDecoder
from rico.domain.shared_process_programs import ProgramSharedDecoder
from ..decoder import FixedBasisDecoder


@torch.no_grad()
def terminal_reference(basis, graph, queries, coefficients, fields):
    device = basis.device
    devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(718181);torch.cuda.manual_seed(718181)
        activity=MechanismActivity(graph,device)
        activity.calibrate(queries)
        old=SignedActivitySharedDecoder(basis,len(activity.outputs))
        old.calibrate(coefficients,activity(queries))
        torch.manual_seed(771199);torch.cuda.manual_seed(771199)
        expanded=ProgramSharedDecoder.expand(old)
        expanded.activity_gain.zero_()
    head=FixedBasisDecoder(basis,fields,old.width)
    state=head.state_dict()
    n=basis.shape[1]
    for name,value in expanded.state_dict().items():
        if name=='input.weight':
            state[name][:,:n].copy_(value[:,:n])
            state[name][:,n:].copy_(value[:,-1:])
        elif name in ('activity_gain','activity_cap'):
            state[name].fill_(value[-1])
        else:
            state[name].copy_(value)
    head.load_state_dict(state,strict=True)
    zero=coefficients.new_zeros(len(coefficients),len(basis),fields)
    oldzero=coefficients.new_zeros(len(coefficients),len(basis),len(expanded.activity_gain))
    torch.testing.assert_close(head(coefficients,zero),expanded(coefficients,oldzero),rtol=1e-5,atol=1e-7)
    return head,dict(initialization='terminal_reference',terminal_channels=len(activity.outputs),
        purpose='matched experimental control for inherited initialization',distillation=False)
