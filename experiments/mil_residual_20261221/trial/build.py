"""Apply a small checked patch to a private copy of the RICO MIL library."""

import hashlib
import shutil
from pathlib import Path


def substitute(path: Path, before: str, after: str) -> None:
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError(f"Unexpected source revision in {path}: {before}")
    path.write_text(text.replace(before, after))


def build(
    arm: str, folder: Path, source: Path = Path("sensitivity/lib")
) -> dict[str, str]:
    """Both arms select on the corrected prediction. Only joint trains on it."""
    if arm not in ("selection", "joint"):
        raise ValueError(arm)
    lib = folder / "lib"
    shutil.copytree(source, lib, ignore=shutil.ignore_patterns("__pycache__"))
    mil = lib / "rico/domain/mil"
    shutil.copyfile(Path(__file__).with_name("off_basis.py"), mil / "off_basis.py")
    substitute(
        mil / "tensors.py",
        "class ResponseContext(TypedDict):",
        "class ResponseContext(TypedDict):\n    residual_bank: Tensor",
    )
    substitute(
        mil / "inputs.py",
        "        context: ResponseContext = ResponseContext(",
        "        context: ResponseContext = ResponseContext(\n"
        '            residual_bank=residual_bank(self.fit_truth, state["basis"]),',
    )
    for module in ("inference", "inputs", "training"):
        if module == "training" and arm == "selection":
            continue
        file = mil / (module + ".py")
        function = "residual_bank" if module == "inputs" else "recover"
        substitute(
            file,
            "import torch\n",
            f"import torch\n\nfrom .off_basis import {function}\n",
        )
    substitute(
        mil / "inference.py",
        "coefficient, _ = model.retrieve(",
        "coefficient, weights = model.retrieve(",
    )
    substitute(
        mil / "inference.py",
        """                predictions.append(
                    program_predict(model, coefficient, ix + env.offsets[split], basis)
                    + env.shifts[split][ix]
                )""",
        """                base = program_predict(model, coefficient, ix + env.offsets[split], basis)
                predictions.append(
                    recover(base + env.shifts[split][ix], weights, env.context["residual_bank"])
                )""",
    )
    if arm == "joint":
        substitute(
            mil / "training.py",
            "    return ObjectiveInputs(",
            '    prediction = recover(prediction, weights, env.context["residual_bank"])\n'
            "    return ObjectiveInputs(",
        )
    files = ["tensors", "inputs", "training", "inference", "off_basis"]
    digests = {}
    for name in files:
        path = mil / (name + ".py")
        compile(path.read_text(), str(path), "exec")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests
