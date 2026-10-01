"""Exact fixed-B210, V=B A control using the sweep's rebuilt upstream inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import torch
import run_full_basis_sweep as d
from resume_full_basis_sweep import scalar_dumps

class SharedReference(d.Runner):
    def __init__(self,a):
        super().__init__(a)
        self.parent_out=self.out;self.parent_method=self.method
        self.out=self.parent_out/'shared210_reference';self.out.mkdir(exist_ok=True)
        self.method=hashlib.sha256((self.parent_method+d.f.sha(Path(__file__))).encode()).hexdigest()
        receipt=dict(method_hash=self.method,parent_method_hash=self.parent_method,
            source_revision=os.environ['GITHUB_SHA'],variant='fixed B210; V=Q C=B A; learned C210x64',
            upstream='Exact cached 25-epoch upstream initialization from original B210_S64',
            config=self.plan,HOLD_outcome_access=False)
        path=self.out/'method_receipt.json'
        if path.exists():assert json.loads(path.read_text())['method_hash']==self.method
        else:d.f.fresh.write(path,receipt)

    def initial_dependencies(self,k):
        assert k==210
        assert (self.parent_out/'upstream/210/latest.pt').exists()
        destination,method=self.out,self.method
        try:
            self.out,self.method=self.parent_out,self.parent_method
            return super().initial_dependencies(k)
        finally:self.out,self.method=destination,method

    def construct(self,env,k,rank):
        assert (k,rank)==(210,64)
        f=d.f;monitor=self.monitor(env);model,cfg,receipt=f.initialize(env,monitor,self.seed)
        spec=dict(id='S210_S64',program_enabled=True,rank=rank,depth=0,assignments='real',basis='span_of_fixed_B')
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(771199);torch.cuda.manual_seed(771199)
            head=d.ProgramSharedDecoder.expand(model.shared_decoder);head.activity_gain.zero_();head=d.widen(head)
            model.shared_decoder=head
            q,r=torch.linalg.qr(head.basis,mode='reduced')
            projected=env[7]['fit'].float()@q
            _,vectors=torch.linalg.eigh(projected.T@projected)
            basis=q@vectors[:,-rank:].flip(1)
            program=f.FinalPrograms(model.activity,env[1],spec,{'Q':q},model.core);model.activity=program
            activity=f.all_activities(program,torch.arange(self.builder.n,device='cuda'))
            u=activity.T@f.ridge(activity,env[7]['fit'].float()@basis)
            program.U.copy_(u/f.spectral(u).clamp_min(1e-12));program.C.copy_(q.T@basis)
            rms=((activity@program.U)@program.gene_basis().T).square().mean(1).sqrt()
            program.field_scale.copy_(rms[rms>1e-12].median().clamp_min(1e-12));program.constrain()
            coefficient=f.coefficient_query(model,env[2],env[4],env[5],self.idx)[0]
            calibration=f.calibrate(model,coefficient,self.idx,.05)
            a=torch.linalg.solve_triangular(r,program.C,upper=True)
            composition_error=float((head.basis@a-program.gene_basis()).abs().max())
            assert composition_error<1e-5 and not head.basis.requires_grad and head.width==64
        cfg=dict(cfg,reconstruction_frame='decoded_gene');opt,gain=f.fresh.optimizers(model,cfg,'real')
        # A discarded gradient probe checks the new coefficient map. No update or RNG drift.
        training=model.training
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(1881);model.train();rows=self.idx[:16]
            hidden=f.j.r.hide_for(env[4],rows,torch.Generator(device='cuda').manual_seed(1881),cfg)
            prepared=f.PreparedEpisodes(env[4],[(rows,hidden)])
            with model.core.reuse_evidence():loss,_=self.objective(model,env,rows,prepared,hidden,cfg)
            loss.backward();cg=float(program.C.grad.norm());ug=float(program.U.grad.norm())
            assert cg>0 and ug>0
            opt.zero_grad(set_to_none=True);gain.zero_grad(set_to_none=True)
        model.train(training)
        check=dict(passed=True,composition_max_error=composition_error,C_gradient_norm=cg,U_gradient_norm=ug,
            response_basis_frozen=True,decoder_width=64,method_hash=self.method,HOLD_outcome_access=False)
        f.fresh.write(self.out/'training_integration.json',check)
        print('SHARED210_INTEGRATION',json.dumps(check),flush=True)
        return model,cfg,opt,gain,dict(initialization=receipt,calibration=calibration,composition_check=check)

if __name__=='__main__':
    json.dumps=scalar_dumps
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runner=SharedReference(a);runner.arm(210,64);signal.alarm(0)
