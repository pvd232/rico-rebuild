from viper.artifact_values import Readable


def load(value: Readable) -> bytes:
    with value.open() as f:
        return f.read()
