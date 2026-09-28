# teacher_anchor: verified fixed-epoch results

Fresh teacher15/student16; measured FIT response supervision; no old predictor targets, ensembles, or joint refinement. Primary endpoints were fixed before training.

| Mode | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |
|---|---:|---:|---:|---:|
| control | 0.577257950578 | 0.574848930508 | 0.579629846723 | 0.349052925794 |
| kl01_rotate | 0.578199326770 | 0.577331606297 | 0.578938360500 | 0.349036978228 |
| coordinate01 | 0.577432662569 | 0.576513376409 | 0.578403272135 | 0.348781687249 |
| coordinate1 | 0.578241413491 | 0.577703184498 | 0.578873846125 | 0.349135546571 |

| Mode | Teacher seed | Student seed | HOLD | TUNE |
|---|---:|---:|---:|---:|
| control | 123460 | 123460 | 0.579629846723 | 0.348403435437 |
| control | 123460 | 123461 | 0.578790759546 | 0.349469854169 |
| control | 123461 | 123460 | 0.575762265535 | 0.348221020124 |
| control | 123461 | 123461 | 0.574848930508 | 0.350117393445 |
| kl01_rotate | 123460 | 123460 | 0.577331606297 | 0.348647343057 |
| kl01_rotate | 123460 | 123461 | 0.578938360500 | 0.349392419920 |
| kl01_rotate | 123461 | 123460 | 0.577863427949 | 0.348775225138 |
| kl01_rotate | 123461 | 123461 | 0.578663912333 | 0.349332924798 |
| coordinate01 | 123460 | 123460 | 0.578125690622 | 0.348285476279 |
| coordinate01 | 123460 | 123461 | 0.578403272135 | 0.349507014075 |
| coordinate01 | 123461 | 123460 | 0.576513376409 | 0.347690969645 |
| coordinate01 | 123461 | 123461 | 0.576688311110 | 0.349643288998 |
| coordinate1 | 123460 | 123460 | 0.577703184498 | 0.348771472814 |
| coordinate1 | 123460 | 123461 | 0.578873846125 | 0.349915716548 |
| coordinate1 | 123461 | 123460 | 0.577751930083 | 0.348405823181 |
| coordinate1 | 123461 | 123461 | 0.578636693257 | 0.349449173740 |

Executed source: `f81bff4fcbffa7a3d2de82d9283051834898ac62`. [Run 36394624253](https://github.com/pvd232/rico-rebuild/actions/runs/36394624253). Cloud revision: `92f804c812db0c1ff09ec98845b59c45e8f5d9baff28156f4cca92706747120f`.

All 48 checkpoints replayed exactly in a fresh process; all 230 cloud files were individually verified.

See [receipt.json](receipt.json) for exact checkpoint and teacher-key hashes, cloud paths and model factory. See [the combined interpretation](../TEACHER_STABILIZATION_2026-09-28.md) for the screening/confirmation distinction and limitations.
