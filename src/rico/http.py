"""Transfer large pinned source files with a plan-pinned aria2 executable."""

import hashlib
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import httpx

from rico.config import Aria2Config, FormPostConfig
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

_PERSISTED_RESPONSE_HEADERS = frozenset(
    {
        "content-type",
        "content-encoding",
        "content-length",
        "etag",
        "last-modified",
        "digest",
        "content-digest",
    }
)


def _persisted_response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Retain only representation headers accepted by VIPER receipts."""
    return {
        key.lower(): value
        for key, value in headers.items()
        if key.lower() in _PERSISTED_RESPONSE_HEADERS
    }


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
            raise HttpRetrievalError("source response lacks an allowed redirect")
        terminal_url = str(response.url.join(location))
    elif response.status_code == 200:
        terminal_url = str(response.url)
    else:
        raise HttpRetrievalError(
            f"source resolution returned status {response.status_code}"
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


@http(id="form_post", config=FormPostConfig)
def transfer_form_post(context: HttpContext[FormPostConfig]) -> HttpResult:
    """Stream one reviewed form POST into VIPER's pinned download boundary."""
    if context.credential is not None:
        raise ValueError(
            "form POST transport does not accept credential-bearing requests"
        )
    context.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = context.destination.with_suffix(context.destination.suffix + ".tmp")
    observed_bytes = 0
    try:
        with httpx.Client(
            follow_redirects=True,
            max_redirects=context.policy.max_redirects,
            timeout=context.config.connection_timeout_seconds,
            trust_env=False,
        ) as client:
            with client.stream(
                "POST",
                str(context.request.url),
                headers=dict(context.request.headers),
                data=context.config.form,
            ) as response:
                if response.status_code not in context.policy.accepted_statuses:
                    raise HttpRetrievalError(
                        f"form POST returned status {response.status_code}"
                    )
                with temporary.open("wb") as stream:
                    for chunk in response.iter_bytes():
                        observed_bytes += len(chunk)
                        if observed_bytes > context.policy.max_body_bytes:
                            raise HttpRetrievalError(
                                "form POST exceeded its declared byte limit"
                            )
                        stream.write(chunk)
                terminal_url = str(response.url)
                terminal_status = response.status_code
                response_headers = _persisted_response_headers(response.headers)
        temporary.replace(context.destination)
    finally:
        temporary.unlink(missing_ok=True)
    return HttpResult(
        body=context.destination,
        response=ObservedHttpResponse.model_validate(
            {
                "response_url": terminal_url,
                "status": terminal_status,
                "response_headers": response_headers,
            }
        ),
    )
