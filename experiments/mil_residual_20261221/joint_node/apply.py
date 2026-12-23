"""Adapt the private trainer, retaining the original physical graph and teacher."""

from pathlib import Path


def edit(path: Path, before: str, after: str) -> None:
    source = path.read_text()
    assert source.count(before) == 1, (path, before)
    result = source.replace(before, after)
    compile(result, str(path), "exec")
    path.write_text(result)


raw = Path("frozen/arm/raw_fit.py")
predict = raw.with_name("predict.py")
edit(
    raw,
    "data.identity = torch.cat((start, data.identity), dim=1)",
    "data.identity = torch.cat((start, torch.zeros_like(data.identity), data.identity), dim=1)",
)
edit(
    raw,
    "    params.append(model.step_head)",
    """    params.append(model.step_head)
    from arm import joint
    joint.attach(model,params,seed)""",
)
edit(
    raw,
    "        return step_layers.features(model, env, split)",
    """        from arm import joint
        return joint.inputs(model,step_layers.features(model,env,split),split)""",
)
edit(
    raw,
    '    hashes["programs"]=digest(mil/"programs.py")',
    '''    substitute(t, 'features, fit = steps.features(model,env,"fit"), env.fit', """from arm import joint, step_layers
    features = joint.training_inputs(model,step_layers.features(model,env,"fit"),rows,hidden)
    fit = env.fit""")
    substitute(t, "        total.backward()", """        from arm import joint
        total, link_loss = joint.supervise(model,total,result.terms["gene_correlation"]+result.terms["coefficient"],epoch,batch_number)
        parts = {**parts,"link_loss":link_loss}
        total.backward()""")
    hashes["joint"]=digest(Path(__file__).with_name("joint.py"))
    hashes["programs"]=digest(mil/"programs.py")''',
)
edit(
    raw,
    "        response_identity=False,",
    """        response_identity=False,
        joint_condition=os.environ["CONDITION"],
        joint_train=digest(Path(os.environ["BASE"])/"train.pt"),""",
)
edit(
    predict,
    "interaction=data.identity",
    "interaction=torch.cat((torch.zeros_like(data.identity),data.identity),1)",
)
edit(predict, "ppi=112", "ppi=224")
edit(
    predict,
    "    outputs={}",
    """    outputs={}
    assert spec["joint_condition"]==model.condition==os.environ["CONDITION"]
    assert spec["joint_train"]==digest(Path(os.environ["BASE"])/"train.pt")
    model.oracle=torch.load(Path(os.environ["BASE"])/"oracle.pt",weights_only=True,map_location="cuda")
    model.missing={s:(~o.any(1)).nonzero().flatten() for s,o in [("tune",model.oracle[:82]),("hold",model.oracle[82:])]}""",
)
edit(
    predict,
    "        parts = []",
    """        model.variant="cold"
        parts = []""",
)
edit(
    predict,
    "        assert np.isfinite(outputs[split]).all()",
    """        assert np.isfinite(outputs[split]).all()
        outputs[split+"_logits"]=model.eval_logits.cpu().numpy()
        missing=model.missing[split]
        n=len(missing)
        assert n==(2 if split=="tune" else 5)
        swaps=np.empty((n,n,5000),dtype=outputs[split].dtype)
        for variant in ["zero","observed","shuffled"]+[f"swap{i}" for i in range(n)]:
            model.variant=variant
            parts.clear()
            with patch.object(inference, "recover", capture):
                inference.predict_split(model,env,split,torch.as_tensor(rows,device="cuda"))
            x=torch.cat(parts)
            assert torch.isfinite(x).all()
            if variant.startswith("swap"):
                shift=int(variant[4:])
                for i,row in enumerate(x[missing].cpu().numpy()):
                    swaps[i,(i-shift)%n]=row
            else:
                outputs[split+"_"+variant]=x.cpu().numpy()
        outputs[split+"_swaps"]=swaps
        np.testing.assert_allclose(swaps[np.arange(n),np.arange(n)],outputs[split][missing.cpu().numpy()],atol=1e-6,rtol=1e-5)
        if model.condition=="zero":
            np.testing.assert_array_equal(outputs[split],outputs[split+"_zero"])""",
)
