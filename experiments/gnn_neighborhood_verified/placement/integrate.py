"""Install checked edits on the generated trainer in an isolated fit directory."""

import hashlib
from importlib import import_module
from pathlib import Path
from typing import Any


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def edit(p: Path, old: str, new: str) -> None:
    text = p.read_text()
    if text.count(old) != 1:
        raise ValueError((p, old))
    p.write_text(text.replace(old, new))


def install(mil: Path, hashes: dict[str, Any]) -> None:
    t = mil / "training.py"
    g = mil / "graph_encoder.py"
    teacher = mil / "teacher.py"
    assert (
        digest(t) == "e607abe072e119367beaf59c5b6eb8104370a7994522300c43dec97b3a789280"
    )
    assert (
        digest(g) == "cfc956200ecfbbd2cb242de60c483bd48a8c268dd820de20e593a66948396014"
    )
    edit(
        t,
        "from arm import raw_fit as steps",
        "from placement import hooks as v2\nfrom arm import raw_fit as steps",
    )
    edit(
        t,
        "    best, selected_epoch = -float",
        "    v2.initialize(model,optimizer,gain_optimizer,env)\n    best, selected_epoch = -float",
    )
    edit(
        t,
        "        hidden = env.episodes.hide(rows, hiding)",
        "        hidden = env.episodes.hide(rows, hiding)\n        v2.begin(epoch,batch_number,rows,hidden)",
    )
    edit(
        t,
        "        identity = torch.cat((identity[:, :width] + noise,",
        "        v2.record['noise']=v2.sha(noise)\n        identity = torch.cat((identity[:, :width] + noise,",
    )
    edit(
        t,
        "    full = model.query(features,",
        "    v2.measure('noisy')\n    v2.record['hidden_retrieval_max']=float(weights.detach()[:,hidden].abs().max())\n    full = model.query(features,",
    )
    edit(
        t,
        "        total.backward()",
        "        total,before=v2.augment(model,env,rows,hidden,parts,total,optimizer,gain_optimizer)\n        total.backward()",
    )
    edit(
        t,
        "        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)\n        optimizer.step()",
        "        preclip=torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)\n        optimizer.step()\n        v2.compare_step(model)",
    )
    edit(
        t,
        "        constrain(model)\n        for name",
        "        constrain(model)\n        v2.finish(model,before,preclip)\n        for name",
    )
    edit(
        t,
        '        prediction = predict_split(model, env, "tune")',
        '        prediction = predict_split(model, env, "tune")\n        v2.evaluate(model,env,epoch,prediction)',
    )
    edit(
        g,
        "    return gene_context(",
        "    from placement import hooks as v2\n    v2.relations(edge,message,weights,alpha,active)\n    return gene_context(",
    )
    edit(
        g,
        "        return self.student.body[0](identity) + self.graph_input(torch.cat(results))",
        "        from placement import hooks as v2\n        injection=self.graph_input(torch.cat(results))\n        if v2.capture: v2.record.setdefault('injection_norm',[]).append(float(injection.detach().norm()))\n        return self.student.body[0](identity) + injection",
    )
    edit(
        teacher,
        "        mask = self.tensor(gather >= 0)",
        "        from placement import hooks as v2\n        v2.draws.update(gather.tobytes())\n        mask = self.tensor(gather >= 0)",
    )
    for p in [
        t,
        g,
        teacher,
        Path(__file__),
        Path(__file__).with_name("neighbors.py"),
        Path(__file__).with_name("dose.py"),
        Path(__file__).with_name("trace.py"),
        Path(__file__).with_name("hooks.py"),
        Path(__file__).with_name("response_init.py"),
        Path(__file__).with_name("family_init.py"),
    ]:
        compile(p.read_text(), str(p), "exec")
        hashes[p.stem] = digest(p)


def main() -> None:
    raw_fit = import_module("arm.raw_fit")

    original = raw_fit.prepare

    def prepare(arm: str, folder: Path, source: Path) -> dict[str, Any]:
        hashes = original(arm, folder, source)
        install(folder / "lib/rico/domain/mil", hashes)
        return hashes

    setattr(raw_fit, "prepare", prepare)
    raw_fit.main()


if __name__ == "__main__":
    main()
