# Asymmetric Hopfield with MIL Family64

This document describes the October 4 result. See [the current models](ORIGINAL_SOURCE_MODELS.md) for the original-source reconstruction and confirmed scores.

The adopted expanded-preset benchmark uses modern MIL Family64 at scale 1.0,
ridge penalty 100,000, training temperature 0.075, learning rate 0.0002,
and seed 123457. Family64 contains 64 FIT-supervised coordinates from 6,757
HGNC-group, GO, and UniProt-keyword annotations. The control predictor and its
shifts retain their existing frozen construction.

| FIT / TUNE / HOLD | TUNE Pearson delta | HOLD Pearson delta |
|---|---:|---:|
| 1,703 / 82 / 272 | 0.6388242346972626 | 0.5969482481479693 |

TUNE selected epoch 40, top-k 1600, fixed_055. HOLD ranked the hyperparameters
during development. The user adopted this single-seed result on October 4, 2026.

Native Viper training reproduced the adopted checkpoint byte-for-byte.
Independent Viper benchmark confirmation passed. The complete candidate run
artifact graph is published to Viper Cloud; the independent comparison receipt
is retained in this repository.

[October 4 pointer](../models/archive/asymmetric_hopfield_20261004.json) ·
[Frozen configuration](../archive/configs/frozen_asymmetric_hopfield_mil_family64_2026-10-04.json) ·
[Publication receipt](../archive/reports/hopfield_mil_family64_benchmark/publication.json) ·
[Benchmark verification](../experiments/hopfield_mil_family64_benchmark_20261004/runs/expanded/01M44DAQMTAS8DT2Z7ZWF0B54K/benchmark.result.yaml).

This release used the historical prepared dataset. The current model commands
consume the original-source reconstruction through
[`configs/inputs/hopfield.json`](../configs/inputs/hopfield.json). The current
1,703-gene prior fits have separate measurements; this release's checkpoint and
scores remain bound to its saved configuration, inputs and execution records.

The [September 27 release](../archive/FROZEN_MODEL_20260927.md) preserves the
historical expanded and original presets. The current release covers expanded.
