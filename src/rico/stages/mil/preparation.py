"""Canonical donor-proxy geometry from assembled MIL inputs."""

from __future__ import annotations

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.inputs import (
    load_response_data,
    load_tensor_input,
    proxy_geometry,
    read_manifest,
)
from rico.domain.mil.serialization import (
    save_tensor_file,
)
from rico.stages.mil.components import apply_components


@build(config=BuildConfig)
def canonical_proxy_geometry(context: StageContext[BuildConfig]) -> None:
    """Compute FIT-standardized Family64 cosine geometry for response-graph donor proxies."""

    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    state = load_tensor_input("dependency", context.input_file("dependency"), manifest)
    state = apply_components(state, context)
    result = proxy_geometry(data.episodes, data.split_rows, state)
    save_tensor_file(context.outputs["geometry"], result)
