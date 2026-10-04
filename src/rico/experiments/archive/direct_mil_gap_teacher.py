"""Historical teacher objective rebuilt using only frozen current FIT inputs."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_learning as learning
from rico.experiments.archive import direct_mil_gap_frozen as frozen
base,panel=gap.base,gap.panel
class Teacher(torch.nn.Module):
    def __init__(self,cell_dim,query_dim):
        super().__init__();nn=torch.nn
        self.cell=nn.Sequential(nn.Linear(cell_dim,256),nn.SiLU(),nn.LayerNorm(256),nn.Linear(256,128))
        self.query=nn.Sequential(nn.Linear(query_dim,256),nn.SiLU(),nn.Linear(256,128))
        self.attn_v=nn.Linear(128,128);self.attn_w=nn.Linear(128,1,bias=False)
        self.context=nn.MultiheadAttention(128,4,batch_first=True);self.context_ln=nn.LayerNorm(128)
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.SiLU(),nn.Linear(256,210))
    def forward(self,bag,mask,query):
        value=self.cell(bag)+self.query(query)[:,None,:]
        context,_=self.context(value,value,value,key_padding_mask=~mask,need_weights=False)
        value=self.context_ln(value+context)
        logits=self.attn_w(torch.tanh(self.attn_v(value))).squeeze(-1).masked_fill(~mask,-1e9)
        pooled=(torch.softmax(logits,1)[:,:,None]*value).sum(1)
        return F.normalize(pooled,dim=1),self.head(pooled)
@torch.no_grad()
def infer(model,bag,mask,q):
    chunks=[]
    for start in range(0,len(q),128):chunks.append(model(bag[start:start+128],mask[start:start+128],q[start:start+128])[0])
    return torch.cat(chunks)
def run(args):
    data=gap.context(args);gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    source=base._load_data(stack_root=args.stack,scoring_path=data["scoring"],
        teacher_root=gap.ROOT/"current_teacher_inputs",max_cells=base.MAX_CELLS,device=data["device"])
    if not np.array_equal(source.coeff["fit"],data["memory"].cpu().numpy()):raise RuntimeError("Teacher current FIT target drift")
    base.seed_all(123460)
    model=Teacher(source.bags_fit.shape[2],source.identity["fit"].shape[1]).to("cuda")
    bag=torch.tensor(source.bags_fit,device="cuda");mask=torch.tensor(source.masks_fit,device="cuda")
    query=torch.tensor(source.identity["fit"],device="cuda")
    coeff=torch.tensor(source.coeff["fit"],device="cuda")
    decoder=torch.tensor(source.decoder,device="cuda");truth=torch.tensor(source.matched_fit,device="cuda")
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(123460);history=[]
    for epoch in range(1,49):
        model.train();values=[]
        order=torch.randperm(len(query),generator=gen,device="cuda")
        for start in range(0,len(order),128):
            idx=order[start:start+128];_,pred=model(bag[idx],mask[idx],query[idx])
            mse=F.mse_loss(pred,coeff[idx]);gene=F.mse_loss(pred@decoder.T,truth[idx]);loss=mse+gene
            corr=1-base.rowcorr_t(pred,coeff[idx]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            values.append([float(v.detach()) for v in (loss,mse,gene,corr)])
        history.append({"epoch":epoch,"FIT_loss":dict(zip(("total","coefficient_MSE","gene_MSE","coefficient_corr_loss"),np.mean(values,axis=0).tolist()))})
        print("REBUILT_TEACHER_EPOCH",json.dumps(history[-1]),flush=True)
    model.eval();keys=infer(model,bag,mask,query)
    torch.save({"state_dict":model.state_dict(),"epoch":48},args.out/"teacher.pt")
    np.savez_compressed(args.out/"teacher_replay_inputs.npz",bag=source.bags_fit,mask=source.masks_fit,query=source.identity["fit"])
    np.save(args.out/"teacher_keys.npy",keys.cpu().numpy())
    protocol={"method":"Historical additive 4-head attention topology; raw coefficient MSE + gene MSE; 48 fixed epochs",
        "differences_from_archive":["Current FIT-only response64 cell bags and Family64 conditioning retained",
            "No historical core83/response40 conditioning or historical 210+control bag reconstruction"],
        "classification":"Nearest legal method counterpart, not exact historical teacher reconstruction",
        "seed":123460,"batch_seed_offset":0,"model_seed_offset":0,"history":history,
        "current_inputs":source.diagnostics,"FIT_plus_TUNE_refit":False,"HOLD_response_truth_access_before_freeze":False}
    base.write_json(args.out/"teacher_protocol.json",protocol)
    spec={"arm":"teacher_FIT_rebuilt","changed":["teacher.generation_method_current_FIT_inputs"],"epochs":16}
    data=learning.data_for({},args,data);data["keys"]=keys
    data["hashes"]={**data["hashes"],str(args.out/"teacher.pt"):base.sha(args.out/"teacher.pt"),
                    str(args.out/"teacher_keys.npy"):base.sha(args.out/"teacher_keys.npy")}
    args.resume=None;rows=learning.train(spec,args,data)
    base.write_json(args.out/"tune_freeze.json",{"selected_epoch":16,"teacher_epoch":48,
        "fixed_historical_duration":True,"HOLD_response_truth_access_for_arm":False,
        "hold_prediction_sha256":rows[0]["hold_prediction_sha256"]})
    with np.load(data["scoring"],allow_pickle=False) as z:hold=z["global_delta_hold"]
    for r in rows:
        with np.load(Path(r["checkpoint"]).parent/"hold.npz",allow_pickle=False) as z:
            pd=float(panel.pearson_delta(z["gene_delta"],hold));qpd=float(panel.pearson_delta(z["gene_delta_q_only"],hold))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,query_only_hold_PD=qpd,delta_hold=pd-gap.CURRENT,
            recovered_fraction=(pd-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT),selected=True)
        print("GAP_TEACHER_HOLD",json.dumps({k:r[k] for k in ("arm","tune_PD","step03_hold_PD","delta_hold","recovered_fraction")}),flush=True)
    base.write_json(args.out/"results.json",rows)
def verify(args):
    data=gap.context(args)
    with np.load(args.out/"teacher_replay_inputs.npz",allow_pickle=False) as z:
        bag=torch.tensor(z["bag"],device="cuda");mask=torch.tensor(z["mask"],device="cuda");q=torch.tensor(z["query"],device="cuda")
    model=Teacher(bag.shape[2],q.shape[1]).to("cuda")
    model.load_state_dict(torch.load(args.out/"teacher.pt",map_location="cuda",weights_only=False)["state_dict"]);model.eval()
    keys=infer(model,bag,mask,q);error=float(np.max(np.abs(keys.cpu().numpy()-np.load(args.out/"teacher_keys.npy"))))
    if error>1e-6:raise RuntimeError("Teacher replay mismatch")
    data["keys"]=keys;row=panel.read_json(args.out/"results.json")[0]
    student=gap.pinned.initialize("baseline",123460,"cuda")
    student.load_state_dict(torch.load(row["checkpoint"],map_location="cuda",weights_only=False)["state_dict"]);student.eval()
    pred,_=frozen.predict(student,data,.2,4.,data["memory"]);errors={"teacher_keys":error}
    for s in ("tune","hold"):
        with np.load(Path(row["checkpoint"]).parent/(s+".npz"),allow_pickle=False) as z:
            for k in ("coefficients","gene_delta","gene_delta_q_only"):
                e=float(np.max(np.abs(z[k]-pred[s][k])));errors[s+"/"+k]=e
                if e>1e-6:raise RuntimeError("Student replay mismatch")
    base.write_json(args.out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),"errors":errors,
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--verify",action="store_true")
    a=p.parse_args();verify(a) if a.verify else run(a)

