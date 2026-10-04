"""Paired intervention placement with fixed Direct-MIL teacher retrieval.

Basal sequence-conditioned attention is computed once and shared across targets.
Interventions change message values, not attention kernels, in this first test.
Both arms retain the same basal graph context in their nonlinear readout.
All donor embeddings receive exact gradients through deterministic recomputation.
"""
from __future__ import annotations
import argparse
import copy
import json
import torch
from torch import nn
from torch.nn import functional as F
try:
    from rico.experiments.archive import direct_mil_sparse_hetero_model as graph
except ModuleNotFoundError as error:
    if error.name not in {'rico', 'rico.experiments'}:
        raise
    import direct_mil_sparse_hetero_model as graph

RELATIONS = graph.RELATIONS


def sparse_message(alpha, edges, values):
    """Incoming scalar attention times [batch,node,hidden], without edge expansion."""
    src, dst, _ = edges
    batch, n, hidden = values.shape
    if src.numel() == 0:
        return torch.zeros_like(values)
    operator = torch.sparse_coo_tensor(torch.stack((dst, src)), alpha, (n, n)).coalesce()
    flat = values.permute(1, 0, 2).reshape(n, batch * hidden)
    return torch.sparse.mm(operator, flat).reshape(n, batch, hidden).permute(1, 0, 2)


class Layer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.source = nn.ModuleDict({r: nn.Linear(hidden, 32, bias=False) for r in RELATIONS})
        self.target = nn.ModuleDict({r: nn.Linear(hidden, 32, bias=False) for r in RELATIONS})
        self.score = nn.ParameterDict({r: nn.Parameter(torch.randn(32) / 32**.5) for r in RELATIONS})
        self.value = nn.ModuleDict({r: nn.Linear(hidden, hidden, bias=False) for r in RELATIONS})
        self.gate = nn.Linear(hidden, len(RELATIONS))
        nn.init.constant_(self.gate.bias, -1.5)
        self.norm = nn.LayerNorm(hidden)

    def context(self, node, edges):
        active = torch.stack([edges.relations[r][2] for r in RELATIONS], dim=1)
        gates = torch.sigmoid(self.gate(node)) * active.to(node.dtype)
        alphas, messages = [], torch.zeros_like(node)
        for j, r in enumerate(RELATIONS):
            src, dst, _ = edges.relations[r]
            mixed = self.source[r](node)[src] + self.target[r](node)[dst]
            score = (torch.tanh(mixed) * self.score[r]).sum(-1)
            alpha = graph.incoming_softmax(score[:, None], dst, len(node))[:, 0]
            alphas.append(alpha)
            values = self.value[r](node)[None]
            messages = messages + gates[:, j:j+1] * sparse_message(alpha, edges.relations[r], values)[0]
        pre = node + messages
        return self.norm(pre), (pre, gates, *alphas)

    def propagate(self, signal, pre, gates, alphas, edges, message_scale=1.):
        message = torch.zeros_like(signal)
        for j, r in enumerate(RELATIONS):
            message = message + gates[None, :, j:j+1] * sparse_message(
                alphas[j], edges.relations[r], self.value[r](signal))
        # Identical operations on both sides guarantee exact null-signal equality.
        return self.norm(pre[None] + signal + message_scale * message) - self.norm(pre)[None]


class Model(nn.Module):
    def __init__(self, block_dims, hidden=128, layers=4):
        super().__init__()
        self.modalities = tuple(sorted(block_dims))
        self.hidden = hidden
        self.blocks = nn.ModuleDict({name: nn.Sequential(nn.Linear(block_dims[name], 32), nn.GELU(), nn.LayerNorm(32)) for name in self.modalities})
        self.fusion = nn.Sequential(nn.Linear(33 * len(block_dims), hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.layers = nn.ModuleList([Layer(hidden) for _ in range(layers)])
        self.intervention = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.read_node = nn.Linear(hidden, hidden)
        self.read_control = nn.Linear(64, hidden, bias=False)
        self.read_output = nn.Linear(hidden, hidden, bias=False)
        self.identity_scale = nn.Parameter(torch.ones(hidden))
        self.student = nn.Sequential(nn.Linear(hidden + 64, 256), nn.SiLU(), nn.LayerNorm(256), nn.Linear(256, hidden))

    def context(self, blocks, masks, edges):
        if set(blocks) != set(self.modalities) or set(masks) != set(self.modalities):
            raise ValueError('Feature schema mismatch')
        parts = []
        for name in self.modalities:
            mask = masks[name][:, None]
            x = torch.where(mask, blocks[name], torch.zeros_like(blocks[name]))
            parts.extend((self.blocks[name](x) * mask.to(x.dtype), mask.to(x.dtype)))
        node = self.fusion(torch.cat(parts, 1))
        initial, records = node, []
        for layer in self.layers:
            node, record = layer.context(node, edges)
            records.extend(record)
        return (initial, node, *records)

    def signal(self, context, edges, controls, rows, arm, message_scale=1., null=False):
        if arm not in {'early', 'late'}:
            raise ValueError('Unknown intervention placement')
        initial = context[0]
        injection = self.intervention(torch.cat((initial[rows], controls[rows]), 1))
        marker = F.one_hot(rows, num_classes=len(initial)).to(initial.dtype)
        signal = marker[:, :, None] * injection[:, None, :]
        if null:
            signal = signal * 0.
        if arm == 'early':
            width = 2 + len(RELATIONS)
            for j, layer in enumerate(self.layers):
                pre, gates, *alphas = context[2+j*width:2+(j+1)*width]
                signal = layer.propagate(signal, pre, gates, alphas, edges, message_scale)
        return signal

    def encode(self, context, edges, controls, rows, arm, message_scale=1., null=False):
        signal = self.signal(context, edges, controls, rows, arm, message_scale, null)
        baseline = context[1]
        # Nonlinearity before summation preserves target identity in the late arm.
        control = self.read_control(controls[rows])[:, None, :]
        basal = self.read_node(baseline)[None] + control
        changed = basal + F.linear(signal, self.read_node.weight, None)
        pooled = (F.gelu(changed) - F.gelu(basal)).sum(1)
        z = self.read_output(pooled)
        # No bias: a null graph difference remains a zero identity representation.
        return F.layer_norm(z, (self.hidden,), self.identity_scale, None)

    def query(self, z, controls):
        return F.normalize(self.student(torch.cat((z, controls), 1)), dim=1)


def row_correlation(prediction, target):
    """Exact frozen coefficient-correlation denominator, including near zero."""
    a = prediction - prediction.mean(1, keepdim=True)
    b = target - target.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)


def objective(model, z, data):
    query = model.query(z, data['controls'][data['indices']['fit']])
    logits = F.normalize(query, dim=1) @ data['keys'].T / .20
    logits = logits + 4. * (F.normalize(z, dim=1) @ F.normalize(z, dim=1).T)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, -torch.inf)
    prediction = logits.softmax(1) @ data['memory']
    target = data['memory']
    corr = 1 - row_correlation(prediction, target).mean()
    mse = F.mse_loss(prediction, target)
    identity = 1 - F.cosine_similarity(query, data['keys'], dim=1).mean()
    return mse + .2 * corr + identity, {'coefficient_MSE': mse, 'coefficient_corr_loss': corr, 'teacher_identity': identity}


def exact_train_step(model, data, arm, optimizer, chunk_size):
    """Exact full-FIT gradients with all donor dependencies and one optimizer step.

    Common graph context is a differentiable boundary: chunk VJPs accumulate at
    its detached leaves, then its original graph is traversed once. The student
    graph is traversed once directly from cached identity leaves. No parameter
    changes, dropout or other random sampling occur between these passes.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    original = model.context(data['blocks'], data['masks'], data['edges'])
    shared = tuple(x.detach().requires_grad_(True) for x in original)
    rows = data['indices']['fit']
    with torch.no_grad():
        cached = torch.cat([model.encode(shared, data['edges'], data['controls'], rows[j:j+chunk_size], arm)
                            for j in range(0, len(rows), chunk_size)])
    leaf = cached.detach().requires_grad_(True)
    loss, terms = objective(model, leaf, data)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite loss')
    loss.backward()
    derivative = leaf.grad.detach()
    for j in range(0, len(rows), chunk_size):
        z = model.encode(shared, data['edges'], data['controls'], rows[j:j+chunk_size], arm)
        z.backward(derivative[j:j+chunk_size])
    outputs, derivatives = [], []
    for source, boundary in zip(original, shared):
        if boundary.grad is not None:
            outputs.append(source)
            derivatives.append(boundary.grad)
    torch.autograd.backward(outputs, derivatives)
    norms = {}
    for name in ('blocks', 'layers', 'intervention', 'student'):
        parameters = list(getattr(model, name).parameters())
        norms[name + '_gradient_norm'] = float(torch.sqrt(sum(p.grad.square().sum() for p in parameters if p.grad is not None)).detach())
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if not torch.isfinite(total_norm):
        raise RuntimeError('Nonfinite gradient')
    optimizer.step()
    return {'loss': float(loss.detach()), **{k: float(v.detach()) for k,v in terms.items()}, **norms,
            'gradient_norm_before_clip': float(total_norm), 'optimizer_steps': 1}


def self_test(device='cpu'):
    torch.manual_seed(872)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    dev = torch.device(device)
    small = torch.tensor([[1e-5, -1e-5]], device=dev)
    original_corr = row_correlation(small, small)
    torch.testing.assert_close(original_corr, torch.tensor([.02], device=dev))
    n, hidden = 6, 8
    blocks = {'ag': torch.randn(n, 9, device=dev)}
    masks = {'ag': torch.ones(n, dtype=torch.bool, device=dev)}
    empty = torch.empty(0, dtype=torch.long, device=dev)
    edges = {r: (empty, empty.clone(), torch.empty(0, device=dev)) for r in RELATIONS}
    src, dst = torch.tensor([0,1,2],device=dev), torch.tensor([1,2,3],device=dev)
    edges['grn'] = (src,dst,torch.ones(3,device=dev))
    edges = graph.prepare_edges(edges,n,dev)
    controls = torch.softmax(torch.randn(n,64,device=dev),1)
    rows = torch.tensor([2,0,4,1],device=dev)
    data = dict(blocks=blocks,masks=masks,edges=edges,controls=controls,indices={'fit':rows},
                keys=F.normalize(torch.randn(4,hidden,device=dev),dim=1),memory=torch.randn(4,5,device=dev))
    model = Model({'ag':9},hidden,2).to(dev)
    context = model.context(blocks,masks,edges)
    for arm in ('early','late'):
        assert torch.count_nonzero(model.encode(context,edges,controls,rows,arm,null=True)) == 0
    one = torch.tensor([0],device=dev)
    early = model.signal(context,edges,controls,one,'early')
    late = model.signal(context,edges,controls,one,'late')
    assert early[0,1].abs().sum() > 0 and early[0,2].abs().sum() > 0
    assert torch.count_nonzero(early[0,3:]) == 0  # two directed hops only
    assert torch.count_nonzero(late[0,1:]) == 0
    assert torch.equal(model.encode(context,edges,controls,rows,'late'), model.encode(context,edges,controls,rows,'late',message_scale=0))
    results = {}
    for arm in ('early','late'):
        direct, cached = copy.deepcopy(model), copy.deepcopy(model)
        opt1 = torch.optim.AdamW(direct.parameters(),lr=.001,weight_decay=.0001)
        opt2 = torch.optim.AdamW(cached.parameters(),lr=.001,weight_decay=.0001)
        ctx = direct.context(blocks,masks,edges)
        z = direct.encode(ctx,edges,controls,rows,arm)
        loss,_ = objective(direct,z,data)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(direct.parameters(),5.)
        expected = {k:None if p.grad is None else p.grad.clone() for k,p in direct.named_parameters()}
        opt1.step()
        observed = exact_train_step(cached,data,arm,opt2,2)
        max_error=0.
        for k,p in cached.named_parameters():
            if expected[k] is None:
                assert p.grad is None,k
            else:
                torch.testing.assert_close(p.grad,expected[k],rtol=2e-4,atol=2e-5,msg=k)
                max_error=max(max_error,float((p.grad-expected[k]).abs().max()))
            torch.testing.assert_close(p,dict(direct.named_parameters())[k],rtol=2e-4,atol=2e-5,msg=k)
        results[arm]={'gradient_max_absolute_error':max_error,'loss_error':abs(float(loss.detach())-observed['loss'])}
    # Direction observer above would fail if source and destination were swapped.
    print('INTERVENTION_SELF_TEST',json.dumps({'device':device,'null_exact':True,'directed_two_hops':True,
          'late_no_transmission_exact':True,'cached_gradients':results}),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.self_test:
        self_test(args.device)
