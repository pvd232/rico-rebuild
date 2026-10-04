# MIL model source

This package implements the current multiple-instance learning (MIL) model.
The Python package name `shared_program` is retained in checkpoint and source references.

| Component | Source |
|---|---|
| Model assembly | `model.py`, `architecture.py` |
| Cell teacher | `teacher.py` |
| Student query and identity | `query.py` |
| Heterogeneous graph | `graph.py` |
| Mechanistic programs and decoder | `programs.py`, `decoder.py` |
| Donor proxies | `proxies.py` |
| Loss and optimizer | `objective.py`, `optimization.py` |
| Alternating training and stopping | `training.py`, `stopping.py` |
| Prediction and persistence | `inference.py`, `serialization.py` |

[Viper stages](../../stages/shared_program/) own artifact boundaries.
[The MIL plan](../../plans/shared_program.py) declares their dependencies.
