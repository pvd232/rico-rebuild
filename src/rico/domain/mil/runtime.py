"""Prepared-model environment with opt-in historical experiment dispatch."""
from contextlib import contextmanager


@contextmanager
def biological_environment(model, env, *, full_graph=False):
    if not hasattr(model.core, 'unified') and not hasattr(model, 'biological'):
        yield env
        return
    from .archive.biological import biological_environment as historical_environment
    with historical_environment(model, env, full_graph=full_graph) as current:
        yield current
