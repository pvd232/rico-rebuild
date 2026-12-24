"""Register new recovery bundles without repeating training or predictions."""

import hashlib
import json
import zipfile
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.outputs import output
from viper.roles import DataRole

from rico_provenance.capture import capture

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "artifacts"
PREFIX = "gs://vp-7abedf2190d7f262fa7880e6b27ab921/vp/recovery/7abedf2190d7f262fa7880e6b27ab921/rico-info-1223/"


def main() -> None:
    seen: dict[str, dict[str, str]] = {}
    for p in ROOT.glob("verified/*.json"):
        seen.update(json.loads(p.read_text())["fits"])
    items = {}
    files = (
        "checkpoint.sha",
        "receipt.sha",
        "training.json",
        "spec.json",
        "replay.json",
        "predictions.npz",
    )
    for path in sorted(DATA.glob("vp-gpu-*/run_*/b_*/receipt.sha")):
        name = path.parent.relative_to(DATA).as_posix()
        if name in seen:
            if (
                seen[name]["receipt_sha256"]
                != hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Changed receipt: {name}")
            continue
        if all((path.parent / f).is_file() for f in files):
            items[name] = PREFIX + name + "/checkpoint.tar"
    if not items:
        print("Already verified", len(seen))
        return
    bundle = Path("inputs/pending.zip")
    with zipfile.ZipFile(bundle, "w") as archive:
        for name in items:
            for file in files:
                archive.writestr(
                    zipfile.ZipInfo(name + "/" + file),
                    (DATA / name / file).read_bytes(),
                )
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundle = bundle.rename(f"inputs/{digest}.zip")
    inventory = bundle.with_suffix(".json")
    inventory.write_text(json.dumps(dict(fits=items, sha256=digest), sort_keys=True))
    role = DataRole.BENCHMARK
    job = stage(
        capture,
        stage_id="rico_cell_information",
        inputs=(
            input("fits", path=str(bundle), data_role=role),
            input("inventory", path=str(inventory), data_role=role),
        ),
        outputs={
            "ledger": output(relative_path="ledger.json", data_role=role),
            "evidence": output(relative_path="fits.zip", data_role=role),
        },
        file_access="declared",
    )
    result = execution.run(
        plan(stage=job, seed=1223, output="ledger", framework="numpy")
    )
    verified = api.verify_run(run=result.path)
    ledger = json.loads(result.outputs["ledger"].read_bytes())
    assert set(ledger["fits"]) == set(items)
    assert hashlib.sha256(result.outputs["evidence"].read_bytes()).hexdigest() == digest
    ledger.update(run=str(verified.run_id), path=str(result.path))
    Path("verified").mkdir(exist_ok=True)
    Path(f"verified/{verified.run_id}.json").write_text(json.dumps(ledger, indent=2))
    print(
        "VIPER VERIFIED", verified.run_id, len(items), "total", len(seen) + len(items)
    )


if __name__ == "__main__":
    main()
