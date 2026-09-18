"""Serialize immutable Pydantic records with repository-wide canonical bytes."""

import json

from pydantic import BaseModel


def canonical_model_json_bytes(model: BaseModel) -> bytes:
    """Serialize one model with sorted keys and exactly one final newline."""
    payload = json.dumps(model.model_dump(mode="json"), indent=2, sort_keys=True)
    return (payload + "\n").encode("utf-8")
