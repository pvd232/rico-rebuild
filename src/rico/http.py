"""Transfer large pinned source files with a plan-pinned aria2 executable."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import httpx

from rico.config import Aria2Config
from viper.http import (
    ExternalExecutableSpec,
    HttpContext,
    HttpResult,
    HttpRetrievalError,
    ObservedHttpResponse,
    http,
)


def observe_aria2_executable() -> ExternalExecutableSpec:
    """Freeze the aria2 binary installed in the plan-authoring environment."""
    selected = shutil.which("aria2c")
    if selected is None:
        raise RuntimeError("aria2c is required to author the atlas download")
    path = Path(selected).resolve()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return ExternalExecutableSpec(
        executable_id="aria2c",
        command="aria2c",
        sha256=digest.hexdigest(),
        bytes=size,
    )


ARIA2_EXECUTABLE = observe_aria2_executable()


def _aria2_command(context: HttpContext[Aria2Config], terminal_url: str) -> list[str]:
    """Build the bounded transfer command without preallocating the destination."""
    return [
        str(context.executables["aria2c"]),
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        "--check-certificate=true",
        "--continue=true",
        f"--connect-timeout={context.config.connection_timeout_seconds}",
        f"--dir={context.destination.parent}",
        "--file-allocation=none",
        f"--max-connection-per-server={context.config.connections}",
        f"--max-tries={context.config.retries}",
        "--min-split-size=16M",
        f"--out={context.destination.name}",
        f"--retry-wait={context.config.retry_wait_seconds}",
        f"--split={context.config.connections}",
        "--summary-interval=30",
        terminal_url,
    ]


@http(id="aria2", config=Aria2Config, executables=(ARIA2_EXECUTABLE,))
def transfer_with_aria2(context: HttpContext[Aria2Config]) -> HttpResult:
    """Resolve the terminal URL, then download it with bounded parallel ranges."""
    if context.credential is not None:
        raise ValueError("aria2 transport does not accept credential-bearing requests")
    with httpx.Client(
        follow_redirects=False,
        timeout=context.config.connection_timeout_seconds,
        trust_env=False,
    ) as client:
        response = client.head(
            str(context.request.url), headers=dict(context.request.headers)
        )
    if response.is_redirect:
        location = response.headers.get("location")
        if location is None or context.policy.max_redirects < 1:
            raise HttpRetrievalError("Figshare response lacks an allowed redirect")
        terminal_url = str(response.url.join(location))
    elif response.status_code == 200:
        terminal_url = str(response.url)
    else:
        raise HttpRetrievalError(
            f"Figshare source resolution returned status {response.status_code}"
        )

    context.destination.parent.mkdir(parents=True, exist_ok=True)
    command = _aria2_command(context, terminal_url)
    subprocess.run(command, check=True, timeout=context.policy.timeout_seconds)
    return HttpResult(
        body=context.destination,
        response=ObservedHttpResponse.model_validate(
            {
                "response_url": terminal_url,
                "status": 200,
                "response_headers": {},
            }
        ),
    )
