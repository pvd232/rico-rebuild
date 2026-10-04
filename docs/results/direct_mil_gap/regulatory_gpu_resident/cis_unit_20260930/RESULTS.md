# Fixed cis-gate matched training result

Run [36681002022](https://github.com/pvd232/rico-rebuild/actions/runs/36681002022) succeeded at source commit `76c5df0df8e9c901fbf3f47defaa9a49eeb7f458`. The run trained one fresh student for 16 epochs on L4 with resident CUDA execution. Runtime was 657.93 seconds (10.97 minutes), peak allocated GPU memory 12.024 GB.

| Model | TUNE PD | HOLD PD |
| --- | ---: | ---: |
| Earlier heterogeneous baseline | 0.662507760 | 0.618852720 |
| Regulatory, learned cis gates | 0.662339774 | 0.618187952 |
| Regulatory, cis gates fixed at 1 | 0.662475735 | 0.618266271 |

The change versus learned gates is +0.000135961 TUNE and +0.000078320 HOLD. The fixed-gate model remains -0.000586449 below the heterogeneous baseline on HOLD. The improvement is small in this single seed.

## Intervention and matching

Both cis traversal directions use a constant gate of 1. The cis gate encoder is initialized identically, retained in the checkpoint, frozen, and bypassed. Occupancy gates remain learned. Region encoders, topology, relation translations, regulatory mixing shares, teacher alignment weight1, input assets, optimizer settings and schedule retain the original definitions. The fixed final epoch supplies the scores.

Seven unit tests passed, including reference/resident output and gradient parity for learned and fixed cis gates. The L4 check compared full-objective gradients and FIT/TUNE/HOLD predictions using trained weights. Maximum query difference was 5.96e-8 and maximum parameter-gradient difference 4.19e-8. Fixed cis gates were checked to equal 1 exactly.

Full initial parameter state, shared initial state and CUDA RNG match the archived model exactly. The completed training-stream hash also matches: `e378dda87a92566ff886435d8b60d96fdce334c60e2cc574071ce52c5daa5b4b`. No steps were clipped; maximum gradient norm was 0.509688. All workflow stages, including artifact publication, succeeded.

## Mechanistic result

On the same final FIT diagnostic probe:

| Quantity | Learned cis gates | Fixed cis gates |
| --- | ---: | ---: |
| Region embedding RMS | 1.178249 | 1.195766 |
| Weighted region-to-gene contribution RMS, second layer | 0.307887 | 0.242205 |
| Regulatory share RMS, second layer | 0.053471 | 0.053465 |
| Cis gate logit RMS | 5.126170 | 0.000000 |

The weighted cis-message contribution fell by 21.33%. Region embedding magnitude grew slightly, while the regulatory mixing share was nearly unchanged. The intervention reduces cis-message magnitude and produces little score recovery. This weakens gate saturation as the primary explanation for the remaining regression.

The next mechanistic question concerns the content and integration of cis messages: whether their topology/evidence represents task-useful response information, and whether joint optimization makes effective use of it. The earlier checkpoint ablation localized harm to this route. The new result does not distinguish those remaining explanations or establish the adequacy of any evidence bottleneck. No further training was launched.

## Receipts

`comparison.json` contains score differences and matched-probe statistics. `protocol.json`, `verification.json`, `analysis.json`, `regulatory/s123460/result.json`, `history.json`, `diagnostics.json`, and `initialization.json` preserve the run evidence. `cloud_results.ref.json` identifies the published full artifact set, including the checkpoint and predictions.

Checkpoint SHA256: `c33edb0b9cb00cb81dee90c8d29e63c5c245e5334f2f9d95d3b24773f4f8325f`. Reproduce the intervention with `--architecture typed --execution resident --cis-gate unit --distillation-weight 1 --seeds 123460 --chunk 64` and the recorded verification receipt. The saved model config records the cis-gate policy. HOLD is exploratory development evidence; this is a single-seed comparison.
