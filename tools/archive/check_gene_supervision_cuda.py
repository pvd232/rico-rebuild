"""CUDA review gates: exact dense reference, masking, gradients, replay, memory."""
from pathlib import Path
from run_gene_supervision import paths
from dataclasses import replace
import argparse,gc,json,subprocess,time
import torch
from rico.commands.run_architecture_suite import write
from rico.domain.shared_program.inputs import read_manifest,load_response_data,load_tensor_input
from rico.domain.shared_program.teacher import CellResponseTeacher,ResidentCellPool,cell_bank
from rico.domain.shared_program.model import construct_model,optimizers,prepare,predict_split,constrain
from rico.domain.shared_program.training import objective_inputs
from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.archive.biological import biological_environment
from rico.domain.shared_program.objective import compute_objective
from rico.domain.shared_program.archive.gene_supervision import profiled_ridge, calibrate
from rico.domain.shared_program.serialization import seed_all,tensor_sha256,state_sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=('control','direct'),required=True)
    parser.add_argument('--freeze-annotations',action='store_true')
    parser.add_argument('--ridge-alpha',type=float,choices=(.01,.1,1.),default=.01)
    parser.add_argument('--annotation-mode',choices=('graph','flat'),default='graph')
    args=parser.parse_args();mode=args.annotation_mode;alpha=args.ridge_alpha;arm=args.arm;freeze=args.freeze_annotations;tick=time.monotonic();folder=Path('inputs/unified')
    manifest=read_manifest(folder/'manifest.json')
    data=load_response_data(folder/'response_data.pt',manifest)
    state=load_tensor_input('dependency',folder/'dependency.pt',manifest)
    pool=ResidentCellPool(**load_tensor_input('cell_pool',folder/'cell_pool.pt',manifest));seed_all(123464)
    teacher=CellResponseTeacher(128,123464).eval();state['keys'],_=cell_bank(teacher,data.fit_view(state),pool,'all')
    del teacher,pool;gc.collect();torch.cuda.empty_cache()
    env=data.environment(state);arch=Architecture(ag_context='affine',unified_width=176,proxy_mode='fixed',annotation_trainable=not freeze,annotation_mode=mode)
    model,_=construct_model(data,env,123464,architecture=arch)
    sibling,_=construct_model(data,env,123464,architecture=replace(arch,annotation_trainable=True))
    initial_sha=state_sha256(model.state_dict().items())
    assert initial_sha==state_sha256(sibling.state_dict().items()),'Initial states differ'
    model.eval();sibling.eval()
    assert torch.equal(predict_split(model,env,'tune'),predict_split(sibling,env,'tune'))
    if mode=='flat':
        core=model.core.unified;captured=[]
        hook=core.operators[1]['hgnc_to_gene'].register_forward_pre_hook(lambda m,a:captured.append(a[0].detach().clone()))
        with torch.no_grad(),biological_environment(model,env):pass
        hook.remove();src,adj=core._adjacency['hgnc_to_gene']
        torch.testing.assert_close(captured[0],adj@core.annotation[src-core.annotation_start],rtol=0,atol=0)
        assert all(not layer['gene_to_'+name].weight.requires_grad for layer in core.operators for name in core.annotation_relations)
    annotation_sha=tensor_sha256(model.core.unified.annotation)
    assert model.core.unified.annotation.requires_grad == (not freeze)
    del sibling;gc.collect();torch.cuda.empty_cache()
    assert model.core.student.body[0].in_features==176 and model.matrix.shape==(304,304)
    model.eval();initial=predict_split(model,env,'tune')
    # Legacy descriptors have no numerical route to student prediction.
    family=state['family'].clone();identity=data.identity.clone()
    state['family'].fill_(float('nan'));data.identity.fill_(float('nan'))
    assert torch.equal(initial,predict_split(model,data.environment(state),'tune')),'Legacy student input remains'
    state['family'].copy_(family);data.identity.copy_(identity)
    del family,identity
    rows=torch.arange(128,device='cuda');hidden=env.episodes.hide(rows,torch.Generator(device='cuda').manual_seed(18))
    def masked_query():
        with torch.no_grad(),biological_environment(model,env) as current,model.core.reuse_evidence():
            return model.query(current.context['student_features']['fit'][rows],prepare(current.episodes,current.episodes.roots['fit'][rows],hidden)).clone()
    query=masked_query();old=state['graph_values'][hidden].clone();state['graph_values'][hidden]=1e6
    assert torch.equal(query,masked_query()),'Hidden response affects masked query'
    state['graph_values'][hidden]=old
    # Verify envelope derivative, including feature standardization and ridge penalty.
    torch.manual_seed(918)
    x=torch.randn(31,9,device='cuda',dtype=torch.float64,requires_grad=True)
    y=torch.randn(31,5,device='cuda',dtype=torch.float64,requires_grad=True)
    detached=profiled_ridge(x,y,alpha);exact=profiled_ridge(x,y,alpha,differentiate_solve=True)
    gd=torch.autograd.grad(detached['total'],x)[0];ge=torch.autograd.grad(exact['total'],x)[0]
    torch.testing.assert_close(gd,ge,rtol=1e-9,atol=1e-11)
    direction=torch.randn_like(x);eps=1e-5
    finite=(profiled_ridge(x+eps*direction,y,alpha)['total']-profiled_ridge(x-eps*direction,y,alpha)['total'])/(2*eps)
    torch.testing.assert_close((gd*direction).sum(),finite,rtol=1e-7,atol=1e-9)
    assert torch.autograd.grad(exact['total'],y,allow_unused=True)[0] is None
    envelope_error=float((gd-ge).abs().max());finite_error=float(((gd*direction).sum()-finite).abs())
    z=(x-detached['mean'])/detached['scale'];w=detached['weight']
    stationarity=(z.T@(z@w-(y-y.mean(0))))/len(x)+alpha*w
    assert stationarity.abs().max()<1e-12
    del x,y,detached,exact,gd,ge,direction,finite,z,w,stationarity
    optimizer,gain=optimizers(model);basis=tensor_sha256(model.shared_decoder.basis)
    model.train();optimizer.zero_grad(set_to_none=True);gain.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    with biological_environment(model,env,full_graph=True) as current,model.core.reuse_evidence():
        batch=objective_inputs(data,model,current,rows,prepare(current.episodes,current.episodes.roots['fit'][rows],hidden),hidden)
        result=compute_objective(batch);genes=model.core._unified_genes
        direct=profiled_ridge(genes[current.episodes.roots['fit']],current.episodes.values,alpha)
        assert genes.shape==(2057,176) and current.episodes.values.shape==(1703,64)
        before=torch.autograd.grad(result.total,genes,retain_graph=True)[0]
        calibration=calibrate(result.total,direct['total'],genes)
        after=torch.autograd.grad(result.total,genes,retain_graph=True)[0]
        assert torch.equal(before,after),'Calibration changed control gradient'
        parameters=[(name,p) for name,p in model.core.unified.named_parameters() if p.requires_grad]
        grads=torch.autograd.grad(direct['total'],[p for _,p in parameters],retain_graph=True,allow_unused=True)
        connected={name:float(g.abs().sum()) for (name,p),g in zip(parameters,grads) if g is not None and g.abs().max()>0}
        assert ('annotation' in connected)==(not freeze) and len(connected)>10,'Direct loss disconnected from graph'
        total=result.total+(calibration['weight']*direct['total'] if arm=='direct' else 0.)
    total.backward();torch.cuda.synchronize();objective_seconds=time.monotonic()-start
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if freeze:assert model.core.unified.annotation.grad is None
    else:assert model.core.unified.annotation.grad.abs().max()>0
    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    optimizer.step();gain.step();constrain(model)
    assert tensor_sha256(model.shared_decoder.basis)==basis
    if freeze:assert tensor_sha256(model.core.unified.annotation)==annotation_sha
    peak=torch.cuda.max_memory_allocated()
    del batch,result,direct,total,current,genes,before,after,grads;gc.collect();torch.cuda.empty_cache()
    prediction=predict_split(model,env,'tune')
    restored,_=construct_model(data,env,123464,architecture=arch);restored.load_state_dict(model.state_dict(),strict=True)
    assert torch.equal(prediction,predict_split(restored,env,'tune')),'Strict checkpoint replay differs'
    report=dict(passed=True,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),arm=arm,
        annotation_mode=mode,gene_ridge_alpha=alpha,annotation_frozen=freeze,annotation_initial_sha256=annotation_sha,identical_arm_initialization=True,initial_model_sha256=initial_sha,legacy_descriptor_poison_invariant=True,
        hidden_response_poison_invariant=True,envelope_gradient_max_error=envelope_error,finite_difference_error=finite_error,
        calibration=calibration,direct_connected_parameters=connected,control_gradient_unchanged=True,strict_reload=True,
        fixed_basis=True,full_graph_resident=True,full_fit_reconstruction_rows=1703,masked_query_rows=128,
        objective_seconds=objective_seconds,peak_gpu_bytes=peak,seconds=time.monotonic()-tick,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    _,out=paths(arm,freeze,alpha,mode)
    out.mkdir(parents=True,exist_ok=True);write(out/'cuda_gate.json',report)
    print('CUDA_GATE',json.dumps({k:v for k,v in report.items() if k!='direct_connected_parameters'}),flush=True)


if __name__=='__main__':main()
