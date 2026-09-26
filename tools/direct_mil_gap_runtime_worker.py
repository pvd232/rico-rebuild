"""Dependency-minimal, parity-gated historical runtime counterfactual."""
import argparse,hashlib,json,os,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
EPOCHS=(8,16,32,48,64,80,96)
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+"\n")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def corr(a,b):
    a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
    return (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)
class Student(nn.Module):
    def __init__(self):
        super().__init__();self.body=nn.Sequential(nn.Linear(176,256),nn.SiLU(),nn.LayerNorm(256),nn.Linear(256,256),nn.SiLU())
        self.proto=nn.Linear(256,128);self.weight=nn.Linear(256,1)
    def details(self,x):
        h=self.body(x);proto=F.normalize(self.proto(h).reshape(len(x),1,128),dim=2);pi=torch.softmax(self.weight(h),1)
        return F.normalize(torch.sum(pi[:,:,None]*proto,1),dim=1),proto,pi
def main(args):
    if not os.environ.get("GITHUB_ACTIONS") or platform.node()!="mantra-rico-l4-regular-2":raise RuntimeError("Actions L4 only")
    torch.manual_seed(123483);torch.cuda.manual_seed_all(123483);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_float32_matmul_precision("highest")
    folder=args.out/args.arm;folder.mkdir(parents=True,exist_ok=True)
    with np.load(args.out/"inputs.npz",allow_pickle=False) as z:arrays=dict(z)
    d={k:torch.tensor(v,device="cuda") for k,v in arrays.items() if v.dtype.kind in "fbiu"}
    memory=np.load(args.memory,allow_pickle=False) if args.memory else arrays["current_memory"]
    mem=torch.tensor(memory,device="cuda");n=len(mem);keys=d["teacher_raw"];keyunit=F.normalize(keys,dim=1)
    model=Student().cuda();model.load_state_dict(torch.load(args.out/"initial.pt",map_location="cuda",weights_only=False)["model_state_dict"])
    def terms(split,idx=None):
        x=d["features_"+split] if idx is None else d["features_"+split][idx]
        z=d["family_"+split] if idx is None else d["family_"+split][idx]
        q,proto,pi=model.details(x)
        logits=torch.logsumexp(torch.einsum("bkd,md->bkm",proto,keys)/.06+torch.log(pi.clamp_min(1e-8))[:,:,None],1)
        logits=logits+0.*(F.normalize(z,dim=1)@F.normalize(d["family_fit"],dim=1).T)
        if split=="fit":
            ids=torch.arange(len(x),device="cuda") if idx is None else idx
            logits=logits.clone();logits[torch.arange(len(x),device="cuda"),ids]=-torch.inf
        prediction=torch.softmax(logits,1)@mem
        target=d["target_"+split] if idx is None else d["target_"+split][idx]
        teacher=d["teacher_raw"] if split=="fit" else d["teacher_tune"]
        if idx is not None:teacher=teacher[idx]
        mse=F.mse_loss(prediction,target);cl=1-corr(prediction,target).mean();identity=F.mse_loss(q,teacher)
        return mse+0.*cl+identity,mse,cl,identity
    @torch.no_grad()
    def predict():
        result={}
        for s in ("fit","tune","hold"):
            q,_,_=model.details(d["features_"+s]);fam=d["family_"+s]
            response=F.normalize(q,dim=1)@keyunit.T/.1
            family=12.*(F.normalize(fam,dim=1)@F.normalize(d["family_fit"],dim=1).T)
            logits=response+family;qlogits=response.clone()
            if s=="fit":logits.fill_diagonal_(-torch.inf);qlogits.fill_diagonal_(-torch.inf)
            w=torch.softmax(logits,1);c=(w@mem).cpu().numpy();qc=(torch.softmax(qlogits,1)@mem).cpu().numpy()
            result[s]={"coefficients":c,"coefficients_q_only":qc,"student_query":q.cpu().numpy(),"identity_z":fam.cpu().numpy(),
                "weights":w.cpu().numpy(),"family_logits":family.cpu().numpy(),"response_logits":response.cpu().numpy()}
            if s!="fit":
                result[s]["gene_delta"]=(c@arrays["decoder"].T+arrays["shift_"+s]).astype(np.float32)
                result[s]["gene_delta_q_only"]=(qc@arrays["decoder"].T+arrays["shift_"+s]).astype(np.float32)
        return result
    if args.verify:
        errors={}
        for epoch in EPOCHS:
            p=folder/str(epoch);model.load_state_dict(torch.load(p/"model.pt",map_location="cuda",weights_only=False)["state_dict"]);model.eval()
            pred=predict()
            for s,values in pred.items():
                with np.load(p/(s+".npz"),allow_pickle=False) as z:
                    for k,v in values.items():errors[f"{epoch}/{s}/{k}"]=float(np.max(np.abs(v-z[k])))
        if max(errors.values())>1e-6:raise RuntimeError("Runtime fresh replay failed")
        write(folder/"verification.json",{"verified":True,"max_error":max(errors.values()),"errors":errors});return
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(123460+52);history=[]
    for epoch in range(1,97):
        order=torch.randperm(n,generator=gen,device="cuda");model.train()
        for start in range(0,n,128):
            idx=order[start:start+128];loss=terms("fit",idx)[0]
            torch.randint(0,n,(len(idx),32),generator=gen,device="cuda")
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
        model.eval()
        with torch.no_grad():logged={s:dict(zip(("total","coefficient_MSE","coefficient_corr_loss","identity_loss"),[float(v) for v in terms(s)])) for s in ("fit","tune")}
        history.append({"epoch":epoch,**logged})
        if epoch in EPOCHS:
            p=folder/str(epoch);p.mkdir(parents=True)
            torch.save({"state_dict":model.state_dict(),"epoch":epoch},p/"model.pt")
            for s,v in predict().items():np.savez_compressed(p/(s+".npz"),**v)
            write(p/"history.json",history)
        print("RUNTIME_EPOCH",args.arm,epoch,logged["tune"],flush=True)
    if args.control_checkpoint:
        state=torch.load(args.control_checkpoint,map_location="cuda",weights_only=False)["state_dict"]
        errors={k:float((v-state[k]).abs().max()) for k,v in model.state_dict().items()}
        write(folder/"implementation_parity.json",errors)
        if max(errors.values())>1e-7:raise RuntimeError("Standalone implementation differs from current-runtime cumulative control")
    write(folder/"environment.json",{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,"cuda":torch.version.cuda,
        "memory_sha256":sha(args.memory) if args.memory else None,"input_sha256":sha(args.out/"inputs.npz"),
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--arm",required=True);p.add_argument("--memory",type=Path);p.add_argument("--verify",action="store_true");p.add_argument("--control-checkpoint",type=Path);main(p.parse_args())

