"""Serialize immutable Pydantic records with repository-wide canonical bytes."""

from __future__ import annotations

import json

from pydantic import BaseModel


def canonical_model_json_bytes(model: BaseModel) -> bytes:
    """Serialize one model with sorted keys and exactly one final newline."""
    return pretty_canonical_json_bytes(model)


def pretty_canonical_json_bytes(value: object) -> bytes:
    """Serialize one JSON value with sorted, indented keys and a final newline."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    payload = json.dumps(value, indent=2, sort_keys=True)
    return (payload + "\n").encode("utf-8")


def compact_canonical_json_bytes(value: object) -> bytes:
    """Serialize one JSON value with sorted compact keys and a final newline."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return (payload + "\n").encode("utf-8")


def model_json_bytes(model: BaseModel) -> bytes:
    """Serialize one model in declaration order with exactly one final newline."""
    return (model.model_dump_json(indent=2) + "\n").encode("utf-8")
