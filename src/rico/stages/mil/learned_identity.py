"""Authenticate and prepare G annotation features from the explicit prior sources."""

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.mil.inputs import load_response_data, read_manifest
from rico.domain.mil.learned_identity import prepare_features
from rico.domain.mil.serialization import save_tensor_file


@build(config=BuildConfig)
def prepare_learned_identity(context: StageContext[BuildConfig]) -> None:
    manifest = read_manifest(context.input_file("manifest"))
    data = load_response_data(context.input_file("response_data"), manifest)
    features = prepare_features(
        data,
        context.input_file("annotations"),
        context.input_file("string_availability"),
    )
    save_tensor_file(context.outputs["features"], features)
