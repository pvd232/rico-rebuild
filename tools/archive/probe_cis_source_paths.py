"""Frozen-checkpoint, exact additive tracing of final cis message sources."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from probe_cis_content_mixing import readout, row_pd
from probe_regulatory_checkpoint_reliance import j, rg, predict


class SourceTrace:
    def __init__(self, model):
        self.core = model.core
        self.rows = []
        self.errors = []
        self.original_one = self.core.one
        def one(pack, capture=False):
            self.pack = pack
            return self.original_one(pack, capture)
        self.core.one = one
        self.hooks = [
            self.core.layers[0].messages['gene_to_region'].register_forward_hook(self.reverse),
            self.core.layers[0].register_forward_hook(self.first),
            self.core.layers[1].messages['region_to_gene'].register_forward_hook(self.cis),
            self.core.layers[1].register_forward_hook(self.final),
        ]

    def reverse(self, module, inputs, output):
        self.reverse_inputs, self.reverse_output = inputs, output

    def first(self, module, inputs, output):
        source, target, edges, active, support, eta, gene_target, *_ = inputs
        state, details = output
        region = ~gene_target
        blend = module.region_mix_logit.sigmoid() * details['present'].any(1, keepdim=True)
        self.before_self = (1-blend)*target*region[:,None]
        self.parts = {'region_evidence': (1-blend)*module.region_self_projection(target)}
        self.parts['tf_response'] = blend*details['contribution'][:,8]
        src, dst, _, _ = self.reverse_inputs[2]
        reverse = self.reverse_output[2]
        roots = self.pack['nodes'][self.pack['first'][self.pack['root_first']]]
        echo = self.pack['nodes'][src] == roots[self.pack['owner'][src]]
        assert reverse is not None
        root_return = target.new_zeros((len(target),2,32)).index_add(
            0, dst, reverse['edge_message']*echo[:,None,None]).reshape(-1,64)
        other_return = details['message'][:,11]-root_return
        factor = blend*details['relation_weight'][:,11:12]
        self.parts['root_gene_return'] = factor*root_return
        self.parts['other_gene_return'] = factor*other_return
        for key in self.parts:
            self.parts[key] = self.parts[key]*region[:,None]
        reconstructed = sum(self.parts.values())
        torch.testing.assert_close(reconstructed[region],state[region],atol=2e-6,rtol=2e-5)
        self.errors.append(float((reconstructed[region]-state[region]).abs().max()))

    def cis(self, module, inputs, output):
        source, target, edge, *_ = inputs
        src, dst, _, _ = edge
        message, present, details = output
        weighted = details['attention']*details['multiplier'][:,None]
        self.mapped = {}
        for name, part in self.parts.items():
            value = module.value(part).reshape(-1,2,32)
            self.mapped[name] = target.new_zeros((len(target),2,32)).index_add(
                0,dst,weighted[...,None]*value[src]).reshape(-1,64)
        reconstructed = sum(self.mapped.values())
        torch.testing.assert_close(reconstructed,message,atol=3e-6,rtol=3e-5)
        self.errors.append(float((reconstructed-message).abs().max()))
        self.pre_value = target.new_zeros((len(target),2,64)).index_add(
            0,dst,weighted[...,None]*self.parts['region_evidence'][src,None,:])
        self.pre_self = target.new_zeros((len(target),2,64)).index_add(
            0,dst,weighted[...,None]*self.before_self[src,None,:])

    def final(self, module, inputs, output):
        graph, details = output
        scale = module.mix_logit.sigmoid()*details['present'].any(1,keepdim=True)*details['relation_weight'][:,10:11]
        self.rows.append(dict(graph=graph,scale=scale,pre_value=self.pre_value,pre_self=self.pre_self,**self.mapped))

    def pop(self):
        cache = {k:torch.cat([r[k] for r in self.rows]) for k in self.rows[0]}
        self.rows.clear()
        return cache

    def close(self):
        for hook in self.hooks:hook.remove()
        self.core.one = self.original_one


def geometry(x):
    x = x.double()
    mean = x.mean(0,keepdim=True)
    singular = torch.linalg.svdvals(x-mean)
    energy = singular.square()
    p = energy/energy.sum().clamp_min(1e-30)
    return dict(rms=float(x.square().mean().sqrt()),
        mean_energy_fraction=float(mean.square().sum()/x.square().sum(1).mean().clamp_min(1e-30)),
        centered_effective_rank=float((-p*p.clamp_min(1e-30).log()).sum().exp()),
        centered_top1_energy=float(p[0]),centered_top5_energy=float(p[:5].sum()))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    root = Path('/home/machina/rico-controlstate-stopping-experiment/direct_mil_regulatory_graph')
    args.assets = root/'36673106677-1/regulatory_assets'
    args.architecture,args.execution,args.chunk = 'typed','reference',64
    j.stage.d.PRESERVE_QUERY_CORE = True
    torch.backends.mha.set_fastpath_enabled(False)
    j.c.base.seed_all(123460)
    ctx,_,fit,ep,keys,shift,_ = rg.setup(args)
    truth = {s:j.c.load(j.r.SOURCE/'truth'/f'{s}.npz') for s in ('tune','hold')}
    for s in truth:np.testing.assert_array_equal(truth[s]['perts'],ctx['perts'][s])
    # A predetermined FIT-only sample supplies all centering vectors.
    fit_index = torch.randperm(len(ep.roots['fit']),generator=torch.Generator(device='cuda').manual_seed(132161),device='cuda')[:256]
    out = dict(models={},fit_indices=fit_index.cpu().tolist(),
        protocol='Frozen final-layer cis attention, gates, relation weights and all earlier computation. Exact additive split: region evidence self path, TF response via occupancy, root gene return via reverse cis, other gene return via reverse cis. Root response is imputed with query excluded. Centering means use 256 predetermined FIT roots only.',
        script_sha256=j.c.base.sha(Path(__file__)),asset_receipt_sha256=j.c.base.sha(args.assets/'asset_receipt.json'))
    for label,run,gate,alignment in [('learned','36673106677-1','learned',1.),('unit','36681002022-1','unit',1.),('alignment_off','36673391364-1','learned',0.)]:
        folder = root/run/'regulatory/s123460'
        model,_ = rg.model_for(123460,'regulatory',fit,ep,64,architecture='typed',distillation_weight=alignment,initial_regulatory_share=.05,cis_gate=gate)
        model.load_state_dict(torch.load(folder/'model.pt',map_location='cuda',weights_only=True)['state_dict'],strict=True)
        model.eval()
        before = j.state_hash(model.state_dict().items())
        trace = SourceTrace(model)
        try:
            baseline = predict(model,ctx,keys,shift)
            cache = trace.pop()
            for ids in fit_index.split(64):
                model.core.one(ep.prepare(ep.roots['fit'][ids]))
            fit_cache = trace.pop()
        finally:trace.close()
        names = ['region_evidence','tf_response','root_gene_return','other_gene_return']
        means = {k:fit_cache[k].mean(0,keepdim=True) for k in names}
        record = dict(checkpoint_sha256=j.c.base.sha(folder/'model.pt'),results={},geometry={},
            max_decomposition_error=max(trace.errors),fit_geometry={k:geometry(fit_cache[k]) for k in names},verification={})
        offset = 0
        for split in ('tune','hold'):
            n = len(ctx['perts'][split]); c = {k:v[offset:offset+n] for k,v in cache.items()};offset+=n
            reproduced = readout(model,ctx,keys,shift,split,c['graph'])
            np.testing.assert_array_equal(reproduced,baseline[split])
            archived = j.c.load(folder/f'{split}.npz')
            np.testing.assert_allclose(reproduced,archived['gene_delta'],atol=5e-6,rtol=5e-4)
            record['verification'][split] = dict(exact_cached_readout=True,archived_max_abs=float(np.abs(reproduced-archived['gene_delta']).max()))
            total = sum(c[k] for k in names)
            zero = c['graph']-c['scale']*total
            graphs = dict(real=c['graph'],zero_cis=zero)
            for key in names:
                graphs['remove_'+key] = c['graph']-c['scale']*c[key]
                graphs['only_'+key] = zero+c['scale']*c[key]
            graphs['remove_evidence_fit_mean'] = c['graph']-c['scale']*means['region_evidence']
            graphs['evidence_fit_mean_only'] = c['graph']-c['scale']*(c['region_evidence']-means['region_evidence'])
            graphs['remove_all_fit_means'] = c['graph']-c['scale']*sum(means.values())
            record['geometry'][split] = {k:geometry(c[k]) for k in names}
            base_pd = row_pd(reproduced,truth[split]['historical'])
            for case,graph in graphs.items():
                pred = reproduced if case=='real' else readout(model,ctx,keys,shift,split,graph)
                pd = row_pd(pred,truth[split]['historical'])
                delta = pd-base_pd
                record['results'].setdefault(case,{})[split] = dict(PD=float(pd.mean()),delta_PD=float(delta.mean()),
                    per_pert_PD=pd.tolist(),per_pert_delta=delta.tolist())
        assert before==j.state_hash(model.state_dict().items())
        record['parameters_unchanged'] = True
        out['models'][label] = record
        print(label,json.dumps({k:{s:round(v['PD'],9) for s,v in vs.items()} for k,vs in record['results'].items()}),flush=True)
        print('GEOMETRY',label,json.dumps(record['geometry']['hold']),flush=True)
        out['seconds'] = time.perf_counter()-started
        j.c.write(args.out/'cis_source_paths.json',out)
        del model,trace,cache,fit_cache,c
        gc.collect();torch.cuda.empty_cache()
    out['complete'] = True
    out['seconds'] = time.perf_counter()-started
    j.c.write(args.out/'cis_source_paths.json',out)
    print('COMPLETE',out['seconds'],flush=True)


if __name__=='__main__':main()
