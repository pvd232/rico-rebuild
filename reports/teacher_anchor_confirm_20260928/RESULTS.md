# teacher_anchor_confirm: verified fixed-epoch results

Fresh teacher15/student16; measured FIT response supervision; no old predictor targets, ensembles, or joint refinement. Primary endpoints were fixed before training.

| Mode | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE |
|---|---:|---:|---:|---:|
| control | 0.576012182625 | 0.575065853325 | 0.576958511924 | 0.348369380574 |
| coordinate1 | 0.577945143841 | 0.577528730640 | 0.578361557041 | 0.349177924983 |

| Mode | Teacher seed | Student seed | HOLD | TUNE |
|---|---:|---:|---:|---:|
| control | 123462 | 123460 | 0.575065853325 | 0.348356077152 |
| control | 123462 | 123461 | 0.576958511924 | 0.348382683996 |
| coordinate1 | 123462 | 123460 | 0.577528730640 | 0.348561434105 |
| coordinate1 | 123462 | 123461 | 0.578361557041 | 0.349794415861 |

Executed source: `238f974007f912505922a8883424e90694d11d58`. [Run 36395019174](https://github.com/pvd232/rico-rebuild/actions/runs/36395019174). Cloud revision: `b86269962d1b8024feb507c50cbcdf8ee1b3c60d106fccb82d8d5f2475be1b7e`.

All 12 checkpoints replayed exactly in a fresh process; all 85 cloud files were individually verified.

See [receipt.json](receipt.json) for exact checkpoint and teacher-key hashes, cloud paths and model factory. See [the combined interpretation](../TEACHER_STABILIZATION_2026-09-28.md) for the screening/confirmation distinction and limitations.
