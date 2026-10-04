"""Resident alternating teacher/predictor training, independent of orchestration."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, replace
import hashlib
import time
import torch
from .objective import ObjectiveInputs, compute_objective
from .architecture import Architecture
from .runtime import biological_environment
from .stopping import learning_rate_multiplier, stop_reason
from .model import construct_model
from .optimization import optimizers, constrain
from .inference import prepare, program_predict, predict_split, TEMPERATURE_MULTIPLIER
from .teacher import CellResponseTeacher, cell_bank, teacher_terms
from .serialization import seed_all, state_sha256, tensor_sha256, tensor_tree


@dataclass(frozen=True)
class TrainingRecipe:
    seed: int = 123460
    predictor_passes: int = 32
    teacher_initial_epochs: int = 25
    program_rank: int = 32
    propagation_depth: int = 0
    architecture: Architecture = field(default_factory=Architecture)
    minimum_passes: int = 0
    plateau_patience: int = 3
    negative_margin: float = .003
    reference_curve: tuple[float, ...] = ()
    proxy_loss_weight: float = .1
    gene_supervision: str = 'off'
    gene_ridge_alpha: float = .01


def train_teacher(data, state, pool, model, optimizer, start, epochs, seed, progress=None):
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
        if progress is not None:
            progress(history[-1])
    model.eval()
    state['keys'],_ = cell_bank(model,data.fit_view(state),pool,'all')
    return history


def objective_inputs(data, model, env, rows, prepared, hidden):
    """Run model forwards once; loss definitions belong to compute_objective."""
    features,fit = env.context['student_features']['fit'],env.fit
    identity = features[rows]
    if model.training:
        noise_std = env.context.get('student_family_noise_std')
        width=env.context.get('unified_width',64)
        if noise_std is None:
            noise_std = features[:,:width].std(0,unbiased=False)
        noise = torch.randn_like(identity[:,:width])*noise_std*.6
        identity = torch.cat((identity[:,:width]+noise,identity[:,width:]),1)
    query = model.query(identity,prepared)
    pred,weights = model.retrieve(query,identity,features,env.keys,fit['memory'],rows,hidden)
    torch._assert_async(weights.detach().masked_fill(~hidden[None],0).abs().amax()==0,
                        'Withheld donors received retrieval weight')
    full = model.query(features,env.context['graph']['fit'])
    weights = weights.pow(1./TEMPERATURE_MULTIPLIER)
    weights = weights/weights.sum(1,keepdim=True)
    prediction = program_predict(model,weights@fit['memory'],rows)+env.shifts['fit'][rows]
    return ObjectiveInputs(
        coefficients=pred,response_basis=fit['decoder'],matched_response=fit['matched'][rows],
        gene_prediction=prediction,gene_target=fit['global_truth'][rows],
        reliability=fit['reliability'][rows],gene_mse_scale=data.gene_mse_scale,
        query=query,teacher_keys=env.keys[rows],retrieval_matrix=model.matrix,
        full_queries=full,reconstruction_target=data.normalized_responses)


def predictor_pass(data, model, optimizer, gain_optimizer, env, epoch, seed, measure_objective=None, lr_multiplier=1., proxy_loss_weight=.1, gene_supervision=None):
    model.train()
    n = len(env.keys)
    for group in optimizer.param_groups:
        group['lr'] = .001*group.get('multiplier',1.)*lr_multiplier
    gain_optimizer.param_groups[0]['lr'] = .05*lr_multiplier
    order = torch.randperm(n,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+29+epoch))
    hiding = torch.Generator(device='cuda').manual_seed(seed+7441+epoch)
    torch.cuda.manual_seed(343434+epoch)
    gain = model.shared_decoder.activity_gain
    gain_sum = torch.zeros_like(gain)
    losses,stream = {},hashlib.sha256()
    for batch_number,rows in enumerate(order.split(128),start=1):
        hidden = env.episodes.hide(rows,hiding)
        optimizer.zero_grad(set_to_none=True)
        gain_optimizer.zero_grad(set_to_none=True)
        with biological_environment(model,env,full_graph=True) as current, model.core.reuse_evidence():
            prepared = prepare(current.episodes,current.episodes.roots['fit'][rows],hidden)
            batch = objective_inputs(data,model,current,rows,prepared,hidden)
            result = compute_objective(batch)
            proxy_mode=getattr(model.core,'proxy_mode','off')
            if proxy_mode != 'off':
                from rico.domain.shared_program.archive.learned_proxy import reconstruction
            proxy_mse,proxy_null=(reconstruction(current.episodes,hidden) if proxy_mode!='off' else (None,None))
            direct=None
            if gene_supervision is not None:
                from rico.domain.shared_program.archive.gene_supervision import profiled_ridge, calibrate
                genes=model.core._unified_genes
                direct=profiled_ridge(genes[current.episodes.roots['fit']],current.episodes.values,gene_supervision['alpha'])
                if gene_supervision.get('weight') is None:
                    gene_supervision.update(calibrate(result.total,direct['total'],genes))
                    gene_supervision['applied_weight']=gene_supervision['weight'] if gene_supervision['mode']=='direct' else 0.
                    print('GENE_CALIBRATION',gene_supervision,flush=True)
        if measure_objective is not None:
            step = (epoch-1)*((n+127)//128)+batch_number
            measure_objective(batch.detached(),epoch,step)
        total,parts = result.total,result.terms
        if proxy_mse is not None:
            parts=dict(parts,proxy_mse=proxy_mse,proxy_null_mse=proxy_null)
            if proxy_mode=='learned':total=total+proxy_loss_weight*proxy_mse
        if direct is not None:
            parts=dict(parts,direct_mse=direct['mse'],direct_penalty=direct['penalty'])
            if gene_supervision['mode']=='direct':total=total+gene_supervision['applied_weight']*direct['total']
        total.backward()
        if proxy_mode=='learned':
            parts['proxy_head_grad_norm']=torch.stack([p.grad.detach().square().sum() for p in model.core.proxy_head.parameters() if p.grad is not None]).sum().sqrt()
        if gain.grad is not None:
            gain_sum.add_(gain.grad.detach(),alpha=len(rows))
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
    return dict(losses={name:value/n for name,value in losses.items()},stream_sha256=stream.hexdigest(),learning_rate_multiplier=lr_multiplier)


def initialize_teacher(data, state, pool, recipe, progress=None):
    """Fit the initial teacher and preserve every state needed by alternating training."""
    if recipe.teacher_initial_epochs != 25 or recipe.architecture.identity_encoder != 'prepared_family64':
        raise ValueError('Initial teacher stage requires 25 epochs and the selected Family64 architecture')
    seed_all(recipe.seed)
    teacher = CellResponseTeacher(128,recipe.seed)
    if recipe.architecture.identity_encoder != 'prepared_family64':
        teacher.biological=MembershipEncoder(state['biological_inputs'],seed=recipe.seed+8802,
            shuffled=recipe.architecture.identity_encoder=='biological_shuffled')
        teacher.register_buffer('biological_fit_rows',data.episodes.roots['fit'].clone())
    teacher_optimizer = torch.optim.AdamW(teacher.parameters(),lr=.001,weight_decay=.0001,fused=True)
    initial_teacher = state_sha256(teacher.state_dict().items())
    teacher_history = train_teacher(data,state,pool,teacher,teacher_optimizer,0,25,recipe.seed,progress=progress)
    return dict(teacher=teacher.state_dict(), optimizer=teacher_optimizer.state_dict(),
                keys=state.pop('keys'), pool_seen=pool.seen.copy(), history=teacher_history,
                initial_sha256=initial_teacher, seed=recipe.seed, epochs=25)


def restore_teacher(data, state, pool, recipe, checkpoint):
    """Restore a completed initialization before constructing the coupled predictor."""
    if checkpoint['seed'] != recipe.seed or checkpoint['epochs'] != 25:
        raise ValueError('Teacher initialization configuration differs')
    teacher = CellResponseTeacher(128, recipe.seed)
    if recipe.architecture.identity_encoder != 'prepared_family64':
        raise ValueError('Separate teacher stages currently require the selected prepared Family64 model')
    teacher.load_state_dict(checkpoint['teacher'], strict=True)
    teacher.eval()
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=.001, weight_decay=.0001, fused=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    state['keys'] = checkpoint['keys']
    seen = checkpoint['pool_seen']
    pool.seen = seen.cpu().numpy().copy() if torch.is_tensor(seen) else seen.copy()
    return teacher, optimizer


def train(data, state, pool, recipe, *, score, accept, progress=None, measure_objective=None, biological_inputs=None, teacher_progress=None, teacher_checkpoint=None):
    """Train from fresh weights; score receives arrays and returns the TUNE metric.

    No HOLD outcomes are accepted. Callbacks own reporting and persistence;
    numerical code has no VIPER, filesystem, or experiment-runner dependency.
    """
    if recipe.predictor_passes < recipe.minimum_passes or recipe.teacher_initial_epochs != 25 or recipe.program_rank != 32:
        raise ValueError('Expected 25 teacher epochs, rank 32, and passes covering the minimum budget')
    recipe.architecture.validate(recipe.program_rank)
    if recipe.gene_supervision not in ('off','control','direct') or recipe.gene_ridge_alpha<=0:
        raise ValueError('Invalid direct gene supervision recipe')
    if recipe.gene_supervision!='off' and (recipe.architecture.unified_width!=176 or recipe.architecture.proxy_mode!='fixed' or recipe.architecture.interaction_bypass!='off'):
        raise ValueError('Direct gene supervision requires matched fixed-proxy unified176')
    if recipe.propagation_depth not in (0, 12):
        raise ValueError('Supported process propagation depths are 0 and 12')
    if state['basis'].shape[1] != 128 or 'keys' in state:
        raise ValueError('Expected untrained, 128-dimensional prepared dependencies')
    if data.tune_truth is None:
        raise ValueError('TUNE targets are required for checkpoint selection')
    if recipe.architecture.identity_encoder != 'prepared_family64':
        from rico.domain.shared_program.archive.biological import MembershipEncoder, replace_family_dependencies
        if biological_inputs is None:raise ValueError('Biological inputs are required')
        state=replace_family_dependencies(data,state,biological_inputs,seed=recipe.seed,
            shuffled=recipe.architecture.identity_encoder=='biological_shuffled')
    origin = tensor_sha256(state['basis'])
    if teacher_checkpoint is None:
        seed_all(recipe.seed)
        teacher = CellResponseTeacher(128,recipe.seed)
        if recipe.architecture.identity_encoder != 'prepared_family64':
            teacher.biological=MembershipEncoder(state['biological_inputs'],seed=recipe.seed+8802,
                shuffled=recipe.architecture.identity_encoder=='biological_shuffled')
            teacher.register_buffer('biological_fit_rows',data.episodes.roots['fit'].clone())
        teacher_optimizer = torch.optim.AdamW(teacher.parameters(),lr=.001,weight_decay=.0001,fused=True)
        initial_teacher = state_sha256(teacher.state_dict().items())
        teacher_history = train_teacher(data,state,pool,teacher,teacher_optimizer,0,25,recipe.seed,progress=teacher_progress)
    else:
        teacher, teacher_optimizer = restore_teacher(data,state,pool,recipe,teacher_checkpoint)
        initial_teacher = teacher_checkpoint['initial_sha256']
        teacher_history = list(teacher_checkpoint['history'])
    env = data.environment(state)
    model,initialization = construct_model(data,env,recipe.seed,recipe.program_rank,recipe.propagation_depth,recipe.architecture)
    optimizer,gain_optimizer = optimizers(model)
    annotation_origin=(None if recipe.architecture.annotation_trainable else tensor_sha256(model.core.unified.annotation))
    gene_supervision=(None if recipe.gene_supervision=='off' else dict(mode=recipe.gene_supervision,alpha=recipe.gene_ridge_alpha,weight=None))
    best,selected_epoch,history = -float('inf'),None,[]
    termination = None
    for epoch in range(1,recipe.predictor_passes+1):
        tick = time.monotonic()
        row = predictor_pass(data,model,optimizer,gain_optimizer,env,epoch,recipe.seed,measure_objective,
            learning_rate_multiplier(epoch,recipe.predictor_passes),recipe.proxy_loss_weight,gene_supervision)
        if annotation_origin is not None and tensor_sha256(model.core.unified.annotation)!=annotation_origin:
            raise RuntimeError('Frozen annotation vectors changed')
        if tensor_sha256(model.shared_decoder.basis) != origin:
            raise RuntimeError('The fixed response basis changed during training')
        teacher_history += train_teacher(data,state,pool,teacher,teacher_optimizer,25+epoch-1,1,recipe.seed)
        # Membership encodings refresh within each objective; teacher keys refresh here.
        env = replace(env,keys=state['keys'])
        prediction = predict_split(model,env,'tune')
        value = float(score(prediction,data.tune_truth,epoch))
        if not torch.isfinite(torch.tensor(value)):
            raise RuntimeError('Nonfinite checkpoint-selection metric')
        if gene_supervision is not None:
            from rico.domain.shared_program.archive.gene_supervision import evaluate_probe
            row['gene_probe']=evaluate_probe(model,env,state,data.tune_truth,recipe.gene_ridge_alpha)
            row['gene_supervision']=dict(gene_supervision)
        row.update(epoch=epoch,metrics={'pearson_delta':value},split='tune',pass_seconds=time.monotonic()-tick)
        history.append(row)
        if value > best:
            best,selected_epoch = value,epoch
            accept(dict(schema_version=3,seed=recipe.seed,epoch=epoch,program_rank=recipe.program_rank,
                        propagation_depth=recipe.propagation_depth,architecture=asdict(recipe.architecture),model=model.state_dict(),dependency=state,
                        gene_supervision=None if gene_supervision is None else dict(gene_supervision)))
        if progress:
            progress(row)
        termination = stop_reason([r['metrics']['pearson_delta'] for r in history],recipe)
        if termination:
            break
    snapshot = tensor_tree(dict(schema_version=3,completed_epoch=epoch,model=model.state_dict(),
        optimizer=optimizer.state_dict(),gain_optimizer=gain_optimizer.state_dict(),teacher=teacher.state_dict(),
        teacher_optimizer=teacher_optimizer.state_dict(),dependency=state,pool_seen=pool.seen,seed=recipe.seed,propagation_depth=recipe.propagation_depth,architecture=asdict(recipe.architecture),gene_supervision=gene_supervision))
    report = dict(schema_version=3,architecture=asdict(recipe.architecture),termination=termination or "budget_exhausted",completed_passes=epoch,
        seed=recipe.seed,propagation_depth=recipe.propagation_depth,selected_epoch=selected_epoch,selection=dict(metric='pearson_delta',split='tune',value=best),
        fresh_teacher=True,teacher_initial_sha256=initial_teacher,fresh_predictor=True,
        initialization=initialization,gene_supervision=gene_supervision,history=history,teacher_history=teacher_history,basis_sha256=origin,
        deterministic_algorithms=True,HOLD_outcome_access=False)
    if 'biological_control' in state:
        report['biological_control']={k:v for k,v in state['biological_control'].items() if k not in ('model','shift_beta')}
        report['family64_removed_from_active_paths']=True
        report['biological_encoders']='independent student, teacher and frozen fresh control predictor'
    if 'student_family_intervention' in state:
        report['student_family_intervention'] = state['student_family_intervention']
    return report,snapshot
