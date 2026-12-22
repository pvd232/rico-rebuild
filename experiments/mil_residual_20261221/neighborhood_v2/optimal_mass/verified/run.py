"""Run a single verified experiment. Launch from the directory above verified."""

import io
import tarfile

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.outputs import output
from viper.roles import DataRole

from verified.check import FILES, ROOT, audit
from verified.measure import bounded_rate
from verified.readout import load


def main() -> None:
    archive = ROOT / "inputs" / "gradient_mass.tar"
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive, "w") as tar:
        for name in FILES:
            raw = (ROOT / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    role = DataRole.BENCHMARK
    s = stage(
        audit,
        stage_id="gradient_mass",
        inputs=(input("archive", path=str(archive.relative_to(ROOT)), data_role=role),),
        computations=(bounded_rate,),
        outputs={
            k: output(relative_path=f, loader=load, data_role=role)
            for k, f in (("source", "source.tar"), ("summary", "report.json"))
        },
    )
    result = execution.run(
        plan(stage=s, seed=1221, output="summary", framework="numpy"),
        timeout_seconds=900,
    )
    print(result.path, result.status, flush=True)
    if result.status != "succeeded":
        raise RuntimeError(result.status)
    run = api.verify_run(run=result.path).run_id
    print("VERIFIED", run, flush=True)


if __name__ == "__main__":
    main()
