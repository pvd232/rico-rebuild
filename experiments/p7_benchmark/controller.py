"""Supervise one already-owned P7 GPU worker, collecting compact results only."""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.p7_benchmark.checkin import hashes, read_packet, sha

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "inputs/recovered/p7_benchmark"
TARGET_SHA = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}


def main() -> None:
    """Monitor the exact worker; preserve evidence on completion and release ownership."""
    parser = argparse.ArgumentParser()
    parser.add_argument("vm")
    parser.add_argument("zone")
    parser.add_argument("instance")
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    command = [
        "gcloud",
        "compute",
        "ssh",
        args.vm,
        "--configuration=work",
        "--project=jep-casanare-03",
        "--zone=" + args.zone,
        "--tunnel-through-iap",
        "--quiet",
        "--ssh-flag=-T",
        "--command",
    ]
    prefix = (
        'set -e; test "$(hostname -s)" = '
        + args.vm
        + '; test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/id)" = '
        + args.instance
        + "; cd p7-benchmark; "
    )

    def ssh(script: str, timeout: int = 60) -> bytes:
        return subprocess.check_output(command + [prefix + script], timeout=timeout)

    status = None
    try:
        while time.time() < args.deadline - 90:
            try:
                raw = (
                    ssh(
                        "if test -s tune/status; then cat tune/status; "
                        'elif test -e tune.pid && kill -0 "$(cat tune.pid)" 2>/dev/null; then echo ACTIVE; '
                        "else echo LAUNCH_FAILED; fi"
                    )
                    .decode()
                    .strip()
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                print("Transient status error", exc, flush=True)
                time.sleep(30)
                continue
            if raw != "ACTIVE":
                status = raw
                break
            print(
                "ACTIVE", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True
            )
            time.sleep(30)
        if status != "0":
            try:
                with (DATA / "failure.log").open("wb") as log:
                    log.write(ssh("tail -100 g/hydrate.log; tail -120 tune.log; true"))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                pass
            raise RuntimeError(f"Remote benchmark did not complete: {status}")
        packet = DATA / "packet.tar"
        temp = packet.with_suffix(".tmp")
        with temp.open("wb") as out:
            subprocess.run(
                command + [prefix + "test -f tune/packet.tar; cat tune/packet.tar"],
                stdout=out,
                check=True,
                timeout=180,
            )
        with temp.open("rb") as stream:
            evidence = read_packet(stream)
        receipt = hashes(evidence["receipt.sha"])
        if any(sha(evidence[name]) != digest for name, digest in receipt.items()):
            raise ValueError("packet digest mismatch")
        temp.replace(packet)
        print("PACKET", packet, sha(packet.read_bytes()), flush=True)
    finally:
        # Bare worker contains only hydrated inputs and generated outputs; the
        # successful packet binds the selected independently verified remote
        # checkpoint. A failed attempt's logs are retained, not its checkpoint.
        result = subprocess.run(
            [str(Path.home() / ".local/bin/vp"), "release", args.vm, "--discard"],
            check=False,
            timeout=240,
        )
        if result.returncode:
            print("Release failed; VP lease still bounds worker", flush=True)
    publish()


def publish() -> None:
    """Resolve exact local target bytes and run the verified score stage."""
    for split, digest in TARGET_SHA.items():
        source = ROOT / ".viper/store/objects" / digest[:2] / digest
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("local target identity differs")
        dest = DATA / (split + ".npz")
        if not dest.exists():
            os.link(source, dest)
    subprocess.run(
        [sys.executable, "-m", "experiments.p7_benchmark.checkin"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
