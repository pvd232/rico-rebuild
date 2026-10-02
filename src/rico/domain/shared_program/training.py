"""Resident alternating teacher/predictor training, independent of orchestration."""
from __future__ import annotations
from dataclasses import dataclass, replace
import hashlib
import time
import torch
from torch.nn import functional as F
from rico.domain.shared_response_basis import fixed_target_varpro
from .model import construct_model, optimizers, constrain, prepare, program_predict, predict_split, TEMPERATURE_MULTIPLIER
from .teacher import CellResponseTeacher, cell_bank, teacher_terms, row_correlation_loss_input
from .serialization import seed_all, state_sha256, tensor_sha256, tensor_tree


@dataclass(frozen=True)
class TrainingRecipe:
    seed: int = 123460
    predictor_passes: int = 8
    teacher_initial_epochs: int = 25
    program_rank: int = 32


def train_teacher(data, state, pool, model, optimizer, start, epochs, seed):
    fit = data.fit_view(state)
    n = len(fit['memory'])
    history = []
    for epoch in range(start+1,start+epochs+1):
        torch.manual_seed(seed+501771+epoch)
        torch.cuda.manual_seed(seed+501771+epoch)
        model.eval()
        bank,_ = cell_bank(model,fit,pool,'all')
        model.train()
        sums = {}
        order = torch.randperm(n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+91+epoch)).cpu().numpy()
        for at in range(0,n,128):
            batch = order[at:at+128]
            optimizer.zero_grad(set_to_none=True)
            for ids in pool.chunks(batch,'farthest192',epoch):
                bag,mask = pool.view(ids,'farthest192',epoch)
                parts = teacher_terms(model,fit,bank,torch.as_tensor(ids,device='cuda'),bag,mask,state['anchors'],epoch)
                (sum(parts.values())*(len(ids)/len(batch))).backward()
                for name,value in parts.items():
                    sums[name] = sums.get(name,0.)+len(ids)*float(value.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        history.append(dict(epoch=epoch,losses={name:value/n for name,value in sums.items()}))
    model.eval()
    state['keys'],_ = cell_bank(model,data.fit_view(state),pool,'all')
    return history


def dynamic_environment(data, model, env):
    basis = model.shared_decoder.basis
    memory = data.response_deltas@basis if basis.requires_grad else env.fit['memory']
    return replace(env,context=dict(env.context,memory=memory,decoder=basis),
                   fit=dict(env.fit,memory=memory,decoder=basis))


def objective(data, model, env, rows, prepared, hidden):
    env = dynamic_environment(data,model,env)
    features,fit = env.context['student_features']['fit'],env.fit
    identity = features[rows]
    if model.training:
        noise = torch.randn_like(identity[:,:64])*features[:,:64].std(0,unbiased=False)*.6
        identity = torch.cat((identity[:,:64]+noise,identity[:,64:]),1)
    query = model.query(identity,prepared)
    pred,weights = model.retrieve(query,identity,features,env.keys,fit['memory'],rows,hidden)
    torch._assert_async(weights.detach().masked_fill(~hidden[None],0).abs().amax()==0,
                        'Withheld donors received retrieval weight')
    reliability = fit['reliability'][rows]
    error = (pred@fit['decoder'].T-fit['matched'][rows]).square().mean(1)
    parts = dict(coefficient=.1*(reliability*error*data.gene_mse_scale).mean(),gene_correlation=pred.sum()*0.)
    parts['metric_regularization'] = model.penalty()
    parts['alignment'] = (reliability*(1-F.cosine_similarity(query,env.keys[rows].detach(),dim=1))).mean()
    full = model.query(features,env.context['graph']['fit'])
    parts['reconstruction'] = .1*fixed_target_varpro(full,data.normalized_responses)
    total = sum(parts.values())
    weights = weights.pow(1./TEMPERATURE_MULTIPLIER)
    weights = weights/weights.sum(1,keepdim=True)
    prediction = program_predict(model,weights@fit['memory'],rows)+env.shifts['fit'][rows]
    # Preserve the differentiable training loss. The reported metric is the
    # canonical float64 torch Pearson delta, supplied by the scoring callback.
    loss = .2*(reliability*(1-row_correlation_loss_input(prediction,fit['global_truth'][rows]))).mean()
    total = total-parts['gene_correlation']+loss
    parts['gene_correlation'] = loss
    return total,parts


def predictor_pass(data, model, optimizer, gain_optimizer, env, epoch, seed):
    model.train()
    n = len(env.keys)
    for group in optimizer.param_groups:
        group['lr'] = 0. if group['role']=='basis' else .001*group.get('multiplier',1.)
    gain_optimizer.param_groups[0]['lr'] = .05
    order = torch.randperm(n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+29+epoch))
    hiding = torch.Generator(device='cuda').manual_seed(seed+7441+epoch)
    torch.cuda.manual_seed(343434+epoch)
    gain = model.shared_decoder.activity_gain
    gain_sum = torch.zeros_like(gain)
    losses,stream,gradient = {},hashlib.sha256(),0.
    for rows in order.split(128):
        hidden = env.episodes.hide(rows,hiding)
        prepared = prepare(env.episodes,env.episodes.roots['fit'][rows],hidden)
        optimizer.zero_grad(set_to_none=True)
        gain_optimizer.zero_grad(set_to_none=True)
        with model.core.reuse_evidence():
            total,parts = objective(data,model,env,rows,prepared,hidden)
        total.backward()
        gain_sum.add_(gain.grad.detach(),alpha=len(rows))
        if model.shared_decoder.basis.requires_grad:
            if model.shared_decoder.basis.grad is None:
                raise RuntimeError('Missing warmup basis gradient')
            gradient = max(gradient,float(model.shared_decoder.basis.grad.norm()))
            model.shared_decoder.basis.grad = None
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        constrain(model)
        for name,value in parts.items():
            losses[name] = losses.get(name,0.)+len(rows)*float(value.detach())
        stream.update(rows.cpu().numpy().tobytes())
        stream.update(hidden.cpu().numpy().tobytes())
    gain.grad = gain_sum/n
    torch.nn.utils.clip_grad_norm_([gain],5.,error_if_nonfinite=True)
    gain_optimizer.step()
    constrain(model)
    return dict(losses={name:value/n for name,value in losses.items()},stream_sha256=stream.hexdigest(),basis_gradient_norm=gradient)


def train(data, state, pool, recipe, *, score, accept, progress=None):
    """Train from fresh weights; score receives arrays and returns the TUNE metric.

    No HOLD outcomes are accepted. Callbacks own reporting and persistence;
    numerical code has no VIPER, filesystem, or experiment-runner dependency.
    """
    if recipe.predictor_passes != 8 or recipe.teacher_initial_epochs != 25 or recipe.program_rank != 32:
        raise ValueError('This accepted recipe requires 25 teacher epochs and 8 predictor passes at rank 32')
    if state['basis'].shape[1] != 128 or 'keys' in state:
        raise ValueError('Expected untrained, 128-dimensional prepared dependencies')
    if data.tune_truth is None:
        raise ValueError('TUNE targets are required for checkpoint selection')
    seed_all(recipe.seed)
    origin = tensor_sha256(state['basis'])
    teacher = CellResponseTeacher(128,recipe.seed)
    teacher_optimizer = torch.optim.AdamW(teacher.parameters(),lr=.001,weight_decay=.0001,fused=True)
    initial_teacher = state_sha256(teacher.state_dict().items())
    teacher_history = train_teacher(data,state,pool,teacher,teacher_optimizer,0,25,recipe.seed)
    env = data.environment(state)
    model,initialization = construct_model(data,env,recipe.seed,recipe.program_rank)
    optimizer,gain_optimizer = optimizers(model)
    best,selected_epoch,history = -float('inf'),None,[]
    for epoch in range(1,recipe.predictor_passes+1):
        tick = time.monotonic()
        model.shared_decoder.basis.requires_grad_(epoch<=4)
        row = predictor_pass(data,model,optimizer,gain_optimizer,env,epoch,recipe.seed)
        if tensor_sha256(model.shared_decoder.basis) != origin:
            raise RuntimeError('The fixed response basis changed during training')
        teacher_history += train_teacher(data,state,pool,teacher,teacher_optimizer,25+epoch-1,1,recipe.seed)
        env = data.environment(state)
        prediction = predict_split(model,dynamic_environment(data,model,env),'tune')
        value = float(score(prediction,data.tune_truth,epoch))
        if not torch.isfinite(torch.tensor(value)):
            raise RuntimeError('Nonfinite checkpoint-selection metric')
        row.update(epoch=epoch,metrics={'pearson_delta':value},split='tune',pass_seconds=time.monotonic()-tick)
        history.append(row)
        if value > best:
            best,selected_epoch = value,epoch
            accept(dict(schema_version=2,seed=recipe.seed,epoch=epoch,program_rank=recipe.program_rank,
                        model=model.state_dict(),dependency=state))
        if progress:
            progress(row)
    snapshot = tensor_tree(dict(schema_version=2,completed_epoch=recipe.predictor_passes,model=model.state_dict(),
        optimizer=optimizer.state_dict(),gain_optimizer=gain_optimizer.state_dict(),teacher=teacher.state_dict(),
        teacher_optimizer=teacher_optimizer.state_dict(),dependency=state,pool_seen=pool.seen,seed=recipe.seed))
    report = dict(seed=recipe.seed,selected_epoch=selected_epoch,selection=dict(metric='pearson_delta',split='tune',value=best),
        fresh_teacher=True,teacher_initial_sha256=initial_teacher,fresh_predictor=True,
        initialization=initialization,history=history,teacher_history=teacher_history,basis_sha256=origin,
        deterministic_algorithms=True,HOLD_outcome_access=False)
    return report,snapshot
