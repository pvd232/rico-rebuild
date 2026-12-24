"""Render the pinned P7 training driver with validation-based epoch selection."""

import hashlib
from pathlib import Path

PINNED_DRIVER = "5ba6e9d9c40b9fe8c6ce7eeb7845cdc7df70fd952b35dce4926684e03bc6725c"
RULE = "best_adjusted_tune_min8_patience5_max32"


def replace_once(text: str, old: str, new: str) -> str:
    """Fail closed if a checked source anchor changes."""
    if text.count(old) != 1:
        raise ValueError((old, text.count(old)))
    return text.replace(old, new)


def adapt(source: Path, dest: Path) -> None:
    """Keep original P7 architecture and optimize only selection/checkpoint writes."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED_DRIVER:
        raise ValueError("P7 driver drift")
    text = raw.decode()
    text = replace_once(
        text,
        "    sources(job, c, level, stop)",
        """    sources(job, c, level, stop)
    if stop != 32:
        raise ValueError("selection budget must be 32")
    from .render import sub
    sub(job / "arm/raw_fit.py", "fixed_epoch_32", "best_adjusted_tune_min8_patience5_max32")
    sub(job / "arm/predict.py", '==len(tr["history"])==32', '<=len(tr["history"])')
    sub(job / "arm/predict.py", 'record={"epoch":32', 'record={"epoch":tr["selected_epoch"]')
    sub(job / "arm/predict.py", 'assert abs(pearson(out,target).mean()-record["tune"])<1e-7', 'assert abs(pearson(parts[0].cpu().numpy(),target).mean()-record["tune"])<1e-7')
    sub(job / "placement/hooks.py", '    write("epochs.jsonl", meta)', '    write("epochs.jsonl", meta)\\n    return meta["adjusted"]')
""".rstrip(),
    )
    text = replace_once(
        text,
        "        runtime(lib, c, level, stop)",
        """        runtime(lib, c, level, stop)
        training = lib / "rico/domain/mil/training.py"
        sub(training, '        v2.evaluate(model,env,epoch,prediction)', '        adjusted = v2.evaluate(model,env,epoch,prediction)')
        sub(training, '        value = float(score(prediction, data.tune_truth, epoch))', '        score(prediction, data.tune_truth, epoch)\\n        value = float(adjusted)')
        sub(training, 'if epoch in (8,12,16,20,24,28,32,32):', 'if value > best:')
        sub(training, 'termination = "matched_epoch" if epoch==32 else None', 'termination = "validation_plateau" if epoch >= 8 and epoch - selected_epoch >= 5 else None')
        sub(training, 'rule="fixed_epoch_32"', 'rule="best_adjusted_tune_min8_patience5_max32"')
        sub(lib / "tune_mil.py", '            import shutil\\n            shutil.copyfile(model_path,output/f"model-{payload[\\'epoch\\']}.pt")\\n', '')
""".rstrip(),
    )
    # Source uses a local sub import later within generate; move it before edits.
    text = replace_once(
        text,
        "        from .render import sub\n        spec=json.loads",
        "        spec=json.loads",
    )
    compile(text, str(dest), "exec")
    dest.write_text(text)


if __name__ == "__main__":
    import sys

    adapt(Path(sys.argv[1]), Path(sys.argv[2]))
