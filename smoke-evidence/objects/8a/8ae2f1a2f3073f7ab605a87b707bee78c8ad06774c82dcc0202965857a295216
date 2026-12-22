"""VIPER imports this file alone in a disposable environment."""
import json
from pathlib import Path

def read_json(path:Path):
    return json.loads(path.read_text())

def read_bytes(path:Path):
    with path.open() as src:
        header=src.read(64)
        if not header:raise ValueError('empty artifact')
        return header
