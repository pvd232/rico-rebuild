# Final-layer cis content versus mixing

Completed in 26.08 seconds on L4. Checkpoints: learned cis gates from run36673106677 and fixed-unit cis gates from run36681002022. Both were trained at seed123460 with teacher alignment weight1. All interventions are inference-only.

| Intervention | Learned TUNE | Learned HOLD | Unit TUNE | Unit HOLD |
| --- | ---: | ---: | ---: | ---: |
| Original checkpoint | 0.662339774 | 0.618187952 | 0.662475736 | 0.618266270 |
| Zero final cis contribution; retain weights | 0.662007193 | 0.618762401 | 0.662092654 | 0.618687377 |
| Zero cis; restore established-message weight | 0.662057568 | 0.618800548 | 0.662144444 | 0.618725026 |
| Shuffle seed 20260930 | 0.662063527 | 0.618264442 | 0.662119185 | 0.618238786 |
| Shuffle seed 20260931 | 0.663269165 | 0.618705023 | 0.663144467 | 0.618614381 |
| Shuffle seed 20260932 | 0.662364366 | 0.618539803 | 0.662422853 | 0.618515934 |
| Shuffle mean across three seeds | 0.662565686 | 0.618503089 | 0.662562168 | 0.618456367 |

Earlier heterogeneous baseline: TUNE0.662507760, HOLD0.618852720.

## Interpretation

Removing the final cis contribution while retaining all mixing weights improves HOLD by 0.000574450 in the learned-gate checkpoint and 0.000421107 in the fixed-gate checkpoint. Restoring the displaced weight to the established gene relations adds only 0.000038147 and 0.000037649. Thus 93.8% and 91.8% of the recovery along this ordered two-stage intervention occurs before restoring any established-message weight.

This localizes most of the measured final-layer harm to the cis contribution itself. Dilution of the established messages contributes little in this controlled comparison. Zeroing changes the final graph vector’s direction and magnitude, so the experiment does not separate those aspects of the cis contribution.

The three matched shuffles improve mean HOLD by 0.000315138 and 0.000190097. All three draws improve HOLD for learned gates; two of three improve it for fixed gates. Correct target assignment of the final cis messages has no consistent score advantage in this small screen. The mean TUNE changes are +0.000225912 and +0.000086432, with substantial variation between draws. These permutations are diagnostic controls and were not selected as a predictor.

The earlier finding remains: removing the real final cis contribution reduces TUNE while improving HOLD. These results prioritize the learned cis representation and its cross-type translation over a simple loss of existing-message weight. They leave raw evidence relevance, topology and the representation-learning objective unresolved. The binding bottleneck remains untested as a cause.

## Exact intervention

Let G be the original final graph vector, b the learned gene self/message blend, w the original mixing weights, m_c the final region-to-gene message, and E the normalized mixture of the eight established gene relations:

```text
E = sum_{r<8}(w_r * m_r) / sum_{r<8}(w_r)
G_zero = G - b * w_c * m_c
G_restore = G_zero + b * w_c * E
G_shuffle = G_zero + b * w_c * m_c[permutation]
```

All messages, self states, blend values and relation weights are captured from an unchanged reference forward pass. Only the final gene-root output vector is replaced. Layer1 computation, including earlier cis messages, remains fixed. The student head, teacher donor bank, retrieval metric, temperature multiplier0.975, response gain2 and ridge100 shifts remain unchanged. Occupancy contribution weights retain their original values even during restoration.

For every shuffled draw, genes are grouped within split by exact incoming cis degree and occupancy-relation presence. A randomized cyclic permutation changes all assignments within groups of size at least two. Singleton groups remain unchanged. This moves 78/82 TUNE genes and 269/272 HOLD genes. The three seeds were fixed before execution, and both models use identical permutations.

## Verification and scope

Running the unchanged cached final graph vectors through the downstream head reproduces the ordinary reference predictions exactly. The learned-gate model reproduces its archived predictions exactly. The fixed-gate model differs from its archived resident predictions by at most 7.16e-7 per predicted value. Restored established mixing weights were checked to equal their original total plus the removed cis weight. Model-state hashes remain unchanged.

Raw results include paired per-perturbation PD changes, shuffle coverage, checkpoint hashes and asset/source hashes. This is a local final-layer intervention: earlier regulatory computation and target-dependent receiver weights retain their original information. Three permutations and one training seed do not establish statistical reliability or retrained performance.

## Descriptive message geometry

On HOLD, the mean cosine between the cis message and normalized established-message mixture is 0.07584 for learned gates and 0.02975 for fixed gates. These are coordinates inside the learned model. The response-score interventions supply the evidence of harm; this geometric statistic alone has no biological-quality interpretation.

Reproduction: `tools/probe_cis_content_mixing.py --out <fresh-directory>` using the recorded model roots and assets. Results: `cis_content_mixing.json`. No training was launched.
