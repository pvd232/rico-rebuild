# Isolated context repair results

Run **36181252815**, source **895e8247ec6471c0f2b4bc5670bd19703e26c4bc**, dedicated **mantra-rico-l4-regular-2**. Six new fits completed; all checkpoint verification and cloud publication passed.

| Arm | Selected epoch | Mean TUNE | Mean HOLD | HOLD seed SD |
|---|---:|---:|---:|---:|
| Cached sparse | 8 | 0.329233505 | 0.549343553 | 0.00564219 |
| Deterministic sparse training | 8 | 0.329324070 | 0.551082102 | 0.00681845 |
| Cached sparse + AdaPert losses | 8 | 0.329995016 | 0.549995138 | 0.00680356 |
| Frozen initial alignment projector | 8 | **0.330658439** | **0.551896413** | 0.00741988 |
| Historical current Control64 reference | 16 | 0.347857625 | 0.574710274 | about 0.00105 |

Each candidate was compared with its own matched cached epoch8 control. New models used identical three seeds, optimizer, graph, raw inputs, GenePT queries, Control64, frozen teacher/memory/decoder/correction and 8/16/32 checkpoint schedule. Frozen alignment changes only trainability of the identical seeded response projector. Deterministic sparse changes only Gumbel sampling during training, retaining hard forward selection, the straight-through gradient and graph dropout. The switches were not combined.

Both candidates passed the predeclared eligibility rule: positive mean TUNE gain and at least two of three paired seed wins. Frozen alignment had **+0.000663423 TUNE**, while deterministic sparse had **+0.000090565**. The higher eligible mean TUNE selected frozen alignment before HOLD truth was opened.

HOLD paired gains and crossed seed/perturbation 95% bootstrap intervals:

| Contrast | Mean gain | 95% interval |
|---|---:|---:|
| Deterministic sparse − cached sparse | +0.001738549 | [−0.002428026, +0.005732174] |
| Frozen alignment − cached AdaPert-loss arm | +0.001901276 | [−0.003914750, +0.007283970] |

These are modest architectural improvements with uncertainty spanning zero. Three seeds, a fixed teacher/split and previously observed HOLD limit inference; these intervals omit selection uncertainty. Neither candidate approaches the current Control64 reference, so there is **no production promotion**.

The frozen target projector retains its initial rank and direction statistics by construction. Early context measurements remain highly similar across perturbations (first two frozen-alignment seeds: TUNE mean cosine 0.999851 and 0.999876). A score gain alone cannot show that meaningful sparse context conditioning was recovered. The additive follow-up diagnostic will repeat one joint FIT-mean lesion per selected new model.

The next controlled comparison is the full AlphaGenome initializer under **frozen alignment**, dispatched as run **36182255582** on the same reviewed source. All 138752 AG coordinates remain; four modality projections have the same 32D output widths and every shared initial parameter and downstream RNG state matches the raw reference. GenePT, graph, control, losses and readout remain fixed. This is a feature-source comparison; richer inputs also imply more first-layer parameters.

## Verification and persistence

- **24 saved checkpoints**, including all 18 new checkpoints and six reused controls, replayed every saved prediction field with **zero maximum error**.
- Six complete 32-epoch fit loops took **479.52 seconds** in total. First backward peaked at **0.894 GiB** allocated GPU memory; numerical training remained GPU-resident and used no cell-level ingestion.
- Decision config was pinned to the verified prior diagnostic run and TUNE freeze. Checkpoint reloads verify sampling flags, gradient flags and equality of frozen A to its original paired initialization, which inference replay alone cannot prove.
- Manifest SHA256: `ac67b2e93942c027877b20859b9fa6d12e1f5e9ef1a4a8509f42ef4cf7842541`.
- Selected-mechanism receipt SHA256: `df723434b137e142ceaaf8883340c41c8131921a64049093aa9a114fa3a91c93`.
- Viper snapshot: `ff5091c5f594e6bc5913aa644761575d2a5a847773a9ffe0092fe82d6aba3e87`; **145 files, 558481305 bytes**, all cloud files verified.

The target **0.62 Pearson Delta remains unmet**.
