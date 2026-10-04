"""Trainable typed membership pooling and Family64-free conditioning.

Annotation incidence is an input, not a response-fitted projection. Student,
teacher and control predictor own independent encoders with the same schema.
Hard donor membership is discrete; selected proxy weights remain differentiable.
"""
from contextlib import contextmanager
import copy
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from .learned_proxy import dense_proxy

TYPES = ('gene_family', 'go', 'corum')
LEGACY_KEYS = ('family', 'family_target', 'family_frame', 'control_family',
               'control_target', 'control_frame', 'control', 'control_model',
               'control_selected_epoch', 'control_tune_KL', 'shift')


class MembershipEncoder(nn.Module):
    """Mean messages from typed annotation nodes, then a learned 64D fusion.

There are no per-gene parameters. Missing memberships have zero messages and
an explicit coverage bit. The shuffled arm permutes whole annotation profiles
jointly across types, preserving the annotation vocabulary and column counts.
"""
    def __init__(self, inputs, *, seed, shuffled=False):
        super().__init__()
        device = inputs['memberships'][TYPES[0]]['values'].device
        devices = [device.index or 0] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            count = len(inputs['catalog_to_gene'])
            permutation = torch.arange(count, device=device)
            if shuffled:
                permutation = torch.randperm(count, device=device,
                    generator=torch.Generator(device=device).manual_seed(672031))
            self.register_buffer('permutation', permutation)
            self.messages = nn.ModuleDict()
            for name in TYPES:
                values = inputs['memberships'][name]['values'][permutation].float()
                if values.ndim != 2 or len(values) != count or not bool(((values == 0) | (values == 1)).all()):
                    raise ValueError('Expected binary gene–annotation incidence')
                self.register_buffer(name+'_incidence', values/values.sum(1,keepdim=True).clamp_min(1))
                layer = nn.Linear(values.shape[1], 64, bias=False, device=device)
                nn.init.normal_(layer.weight, std=.125)
                self.messages[name] = layer
            self.fusion = nn.Sequential(nn.Linear(3*65,128,device=device),nn.SiLU(),
                                        nn.Linear(128,64,device=device),nn.LayerNorm(64,device=device))

    def forward(self):
        parts = []
        for name in TYPES:
            incidence = getattr(self,name+'_incidence')
            parts.extend((self.messages[name](incidence), (incidence.sum(1)>0).to(incidence.dtype)[:,None]))
        return self.fusion(torch.cat(parts,1))


def validate_inputs(data, inputs):
    if inputs.get('schema_version') != 1:
        raise ValueError('Unsupported biological input schema')
    if list(inputs['gene_hgnc_ids']) != list(data.episodes.regulatory['hgnc_ids']):
        raise ValueError('Biological and episode gene axes differ')
    mapping = inputs['catalog_to_gene']
    if len(mapping) != data.episodes.gene_count or len(torch.unique(mapping)) != len(mapping):
        raise ValueError('Catalog-to-gene mapping is not bijective')
    for split, rows in data.split_rows.items():
        torch.testing.assert_close(mapping[rows],data.episodes.roots[split],rtol=0,atol=0)
    if set(inputs['memberships']) != set(TYPES):
        raise ValueError('Expected gene-family, GO and CORUM memberships')


class BiologicalControl(nn.Module):
    def __init__(self, inputs, seed, shuffled):
        super().__init__()
        self.biological = MembershipEncoder(inputs,seed=seed+701,shuffled=shuffled)
        self.head = nn.Sequential(nn.Linear(64,256),nn.SiLU(),nn.LayerNorm(256),nn.Dropout(.1),
                                 nn.Linear(256,256),nn.SiLU(),nn.LayerNorm(256),nn.Dropout(.1),nn.Linear(256,64))
        self.to(inputs['catalog_to_gene'].device)

    def forward(self, rows):
        return self.head(self.biological()[rows])


def replace_family_dependencies(data, state, inputs, *, seed, shuffled=False, control_epochs=400):
    """Fresh FIT control KL fit; TUNE control KL selects; FIT-only shift ridge.

The selected control predictor is frozen for response training, matching the
modular baseline. No old control weights, probabilities or Family64 survive.
"""
    validate_inputs(data,inputs)
    device = data.response_deltas.device
    devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+7901)
        model = BiologicalControl(inputs,seed+7901,shuffled)
        optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        targets = inputs['control_targets']
        for split in ('fit','tune'):
            if targets[split].shape != (len(data.split_rows[split]),64):
                raise ValueError('Control target axes differ')
            torch.testing.assert_close(targets[split].sum(1),torch.ones(len(targets[split]),device=device),rtol=1e-5,atol=1e-5)
        roots = data.episodes.roots
        best, selected, weights, history = float('inf'), None, None, []
        for epoch in range(1,control_epochs+1):
            model.train();optimizer.zero_grad(set_to_none=True)
            loss=F.kl_div(model(roots['fit']).log_softmax(1),targets['fit'],reduction='batchmean')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            model.eval()
            with torch.no_grad():
                value=float(F.kl_div(model(roots['tune']).log_softmax(1),targets['tune'],reduction='batchmean'))
            history.append(dict(epoch=epoch,fit_KL=float(loss.detach()),tune_KL=value))
            if value < best:
                best,selected,weights=value,epoch,copy.deepcopy(model.state_dict())
        if weights is None:raise RuntimeError('Control checkpoint selection failed')
        model.load_state_dict(weights);model.eval()
        with torch.no_grad():
            probability={s:model(r).softmax(1) for s,r in roots.items()}
    # Same unstandardized ridge (penalty 100, unpenalized intercept) as baseline.
    with torch.no_grad():
        observed=inputs['observed_control_fit'].double()
        design=torch.cat((observed,torch.ones(len(observed),1,device=device,dtype=torch.float64)),1)
        penalty=torch.eye(design.shape[1],device=device,dtype=torch.float64)*100.;penalty[-1,-1]=0
        target=(data.fit_truth-data.response_deltas).double()
        beta=torch.linalg.solve(design.T@design+penalty,design.T@target)
        shift={}
        for split,p in probability.items():
            control=(p@inputs['cluster_decoder'].float()).double()
            control=torch.cat((control,torch.ones(len(control),1,device=device,dtype=torch.float64)),1)
            shift[split]=(control@beta).float()
        mean=probability['fit'].mean(0);sd=probability['fit'].std(0,unbiased=False).clamp_min(1e-6)
        clean={k:v for k,v in state.items() if k not in LEGACY_KEYS}
        # Targets are training inputs only; inference stores incidence + fresh fit.
        schema={k:inputs[k] for k in ('schema_version','gene_hgnc_ids','memberships','catalog_to_gene')}
        clean.update(biological_inputs=schema,biological_shuffled=shuffled,
            control={s:(p-mean)/sd for s,p in probability.items()},shift=shift,
            biological_control=dict(model=weights,shift_beta=beta,selected_epoch=selected,tune_KL=best,history=history))
        data.identity=torch.cat((torch.zeros_like(data.identity[:,:64]),data.identity[:,64:]),1)
    return clean


def proxy_pack(episodes, pack, roots, hidden=None):
    """Refresh only numerical proxy fields; preserve the compiled graph topology."""
    ep=episodes;pack=dict(pack);nodes=pack['nodes']
    gp=torch.where(nodes<ep.gene_count)[0];gn=nodes[gp]
    qr=ep.row[roots][pack['owner'][gp]]
    if hasattr(ep,'learned_proxy_logits'):
        proxy=dense_proxy(ep,gn,qr,hidden)
    else:
        key=None if hidden is None else id(hidden)
        if key not in ep.biological_top:
            ep.biological_top[key]=ep.similarity.masked_fill(hidden[None],-torch.inf).topk(17,dim=-1)
        top=ep.biological_top[key]
        candidates,logits=top.indices[gn],top.values[gn]
        valid=(candidates!=qr[:,None]) | (qr[:,None]<0)
        position=torch.arange(17,device=nodes.device).expand_as(candidates)
        choice=position.masked_fill(~valid,18).topk(16,largest=False,sorted=True).indices
        donors=candidates.gather(1,choice);logits=logits.gather(1,choice)
        torch._assert_async(torch.isfinite(logits).all(),'Insufficient eligible biological proxy donors')
        torch._assert_async(~((donors==qr[:,None]) & (qr[:,None]>=0)).any(),'Query entered biological proxies')
        if hidden is not None:torch._assert_async(~hidden[donors].any(),'Hidden donor entered biological proxies')
        proxy=(logits.div(.18).softmax(1)[...,None]*ep.values[donors]).sum(1)
    row=ep.row[gn];observed=(row>=0)&(row!=qr)
    if hidden is not None:observed=observed & ~hidden[row.clamp_min(0)]
    seed=ep.values.new_zeros(len(nodes),64)
    seed[gp]=torch.where(observed[:,None],ep.values[row.clamp_min(0)],proxy)
    text=torch.zeros_like(seed);text[gp]=ep.text[gn]*(~observed)[:,None]
    pack.update(seed=seed,text=text)
    return pack


@contextmanager
def biological_environment(model, env, *, full_graph=False):
    """One differentiable feature/graph refresh per objective or evaluation."""
    if hasattr(model.core,'unified'):
        with unified_environment(model,env,full_graph=full_graph) as current:
            yield current
        return
    if not hasattr(model,'biological'):
        yield env
        return
    ep=env.episodes
    old=(ep.similarity,ep.ordinary_top)
    if getattr(ep,'biological_active',False):raise RuntimeError('Nested biological environment')
    genes=model.biological();support=genes[ep.roots['fit']]
    normalized=F.normalize((genes-support.mean(0))/support.std(0,unbiased=False).clamp_min(1e-6),dim=1)
    ep.similarity=normalized@normalized[ep.roots['fit']].T
    ep.ordinary_top=ep.similarity.topk(17,dim=-1);ep.biological_active=True
    ep.biological_top={None:ep.ordinary_top}
    try:
        features={s:torch.cat((genes[ep.roots[s]],v[:,64:]),1) for s,v in env.context['student_features'].items()}
        graphs=dict(env.context['graph'])
        for split in (('fit',) if full_graph else ()):
            template=env.context['graph'][split]
            packs=[]
            for at,pack in enumerate(template['packs']):
                roots=template['roots'][at*template['pack_chunk']:(at+1)*template['pack_chunk']]
                packs.append(proxy_pack(ep,pack,roots))
            graphs[split]=dict(template,packs=packs)
        yield replace(env,context=dict(env.context,student_features=features,graph=graphs))
    finally:
        ep.similarity,ep.ordinary_top=old;ep.biological_active=False
        del ep.biological_top


def teacher_identity(model, fit, rows):
    identity=fit['identity'][rows]
    if hasattr(model,'biological'):
        identity=torch.cat((model.biological()[model.biological_fit_rows[rows]],identity[:,64:]),1)
    return identity


@contextmanager
def unified_environment(model,env,*,full_graph=False):
    core=model.core;ep=env.episodes
    if hasattr(core,'_unified_genes'):raise RuntimeError('Nested unified environment')
    evidence=core.all_evidence();core._unified_evidence=evidence
    ep.biological_active=True;ep.biological_top={None:ep.ordinary_top}
    try:
        genes=core.unified(evidence[0]);core._unified_genes=genes
        if getattr(core,'proxy_mode','off')=='learned' and not getattr(core,'_initializing_proxy',False):
            ep.learned_proxy_logits=core.proxy_head(genes,ep.roots['fit'])
            ep.learned_proxy_cache={}
        messages=core.prior_to_response(genes)
        core._unified_messages=torch.cat((messages,messages.new_zeros(1,64)))
        features={s:genes[ep.roots[s]] for s in env.context['student_features']}
        noise_std=features['fit'].detach().std(0,unbiased=False)
        bypass=getattr(core,'interaction_bypass','off')
        if bypass!='off':
            use_real=bypass=='real' and not getattr(core,'_initializing_bypass',False)
            for split,value in features.items():
                interaction=env.context['interaction_features'][split]
                if interaction.shape!=(len(value),112):raise ValueError('Interaction112 axis mismatch')
                features[split]=torch.cat((value,interaction if use_real else torch.zeros_like(interaction)),1)
        graphs=dict(env.context['graph'])
        for split in (('fit',) if full_graph else ()):
            template=graphs[split]
            packs=[proxy_pack(ep,p,template['roots'][i*template['pack_chunk']:(i+1)*template['pack_chunk']]) for i,p in enumerate(template['packs'])]
            graphs[split]=dict(template,packs=packs)
        yield replace(env,context=dict(env.context,student_features=features,graph=graphs,
            student_family_noise_std=noise_std,unified_width=core.unified.width))
    finally:
        if hasattr(ep,'learned_proxy_logits'):
            del ep.learned_proxy_logits,ep.learned_proxy_cache
        del core._unified_genes,core._unified_evidence,core._unified_messages
        ep.biological_active=False;del ep.biological_top
