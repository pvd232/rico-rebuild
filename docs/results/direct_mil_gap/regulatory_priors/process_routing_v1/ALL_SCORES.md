# All selective-routing scores

Mean per-identity Pearson delta. FIT is the fixed 128-identity monitor; TUNE and HOLD contain all 82 and 272 identities. HOLD is development evidence. Displayed precision records numerical differences; it does not imply practical significance.

The labels `sparse` and `randomized` are implementation identifiers. Their recorded support is effectively dense.

## Initial

| Arm | Intervention | FIT monitor | TUNE | HOLD |
|---|---|---:|---:|---:|
| Direct programs | Full model | 0.429472546197 | 0.663576454362 | 0.619985881083 |
| Direct programs | program disabled | 0.422714455243 | 0.662473487369 | 0.619210056100 |
| Direct programs | propagation disabled | 0.429472546196 | 0.663576454363 | 0.619985881083 |
| Legacy propagation | Full model | 0.429765507522 | 0.663589919453 | 0.620002092137 |
| Legacy propagation | program disabled | 0.422714455245 | 0.662473487369 | 0.619210056100 |
| Legacy propagation | propagation disabled | 0.429472546197 | 0.663576455061 | 0.619985881082 |
| Softmax routing | Full model | 0.429764328047 | 0.663590390032 | 0.620001818765 |
| Softmax routing | program disabled | 0.422714455244 | 0.662473487368 | 0.619210056100 |
| Softmax routing | propagation disabled | 0.429472546198 | 0.663576455061 | 0.619985881082 |
| Softmax routing | optional disabled | 0.429765602768 | 0.663591127082 | 0.620002308977 |
| Entmax routing | Full model | 0.429764482561 | 0.663590643859 | 0.620001853006 |
| Entmax routing | program disabled | 0.422714455245 | 0.662473487368 | 0.619210056100 |
| Entmax routing | propagation disabled | 0.429472546197 | 0.663576455061 | 0.619985881082 |
| Entmax routing | optional disabled | 0.429765602768 | 0.663591127081 | 0.620002308977 |
| Entmax, permuted gates | Full model | 0.429763772804 | 0.663590125651 | 0.620001680793 |
| Entmax, permuted gates | program disabled | 0.422714455243 | 0.662473487369 | 0.619210056100 |
| Entmax, permuted gates | propagation disabled | 0.429472546196 | 0.663576455061 | 0.619985881082 |
| Entmax, permuted gates | optional disabled | 0.429765602769 | 0.663591127082 | 0.620002308977 |

## After six matched updates

| Arm | Intervention | FIT monitor | TUNE | HOLD |
|---|---|---:|---:|---:|
| Direct programs | Full model | 0.432184984106 | 0.663927919281 | 0.620062416049 |
| Direct programs | program disabled | 0.422653554819 | 0.662716160110 | 0.619232868892 |
| Direct programs | propagation disabled | 0.432184984106 | 0.663927919279 | 0.620062416049 |
| Legacy propagation | Full model | 0.432441705070 | 0.663947641314 | 0.620082071429 |
| Legacy propagation | program disabled | 0.422654241231 | 0.662715254914 | 0.619231790059 |
| Legacy propagation | propagation disabled | 0.432227403014 | 0.663929424812 | 0.620079303431 |
| Softmax routing | Full model | 0.432434871634 | 0.663949270153 | 0.620080570186 |
| Softmax routing | program disabled | 0.422654238814 | 0.662715261776 | 0.619231793748 |
| Softmax routing | propagation disabled | 0.432221822356 | 0.663930541854 | 0.620078160602 |
| Softmax routing | optional disabled | 0.432432426882 | 0.663950435113 | 0.620081013116 |
| Entmax routing | Full model | 0.432434805589 | 0.663949579316 | 0.620080559143 |
| Entmax routing | program disabled | 0.422654238256 | 0.662715258402 | 0.619231790357 |
| Entmax routing | propagation disabled | 0.432221884290 | 0.663930588305 | 0.620078091761 |
| Entmax routing | optional disabled | 0.432432487527 | 0.663950484086 | 0.620080942036 |
| Entmax, permuted gates | Full model | 0.432434037776 | 0.663949103717 | 0.620080423444 |
| Entmax, permuted gates | program disabled | 0.422654238589 | 0.662715263839 | 0.619231794301 |
| Entmax, permuted gates | propagation disabled | 0.432221749548 | 0.663930587126 | 0.620078237756 |
| Entmax, permuted gates | optional disabled | 0.432432348745 | 0.663950493542 | 0.620081088037 |

Program-disabled removes only the added shared field. Propagation-disabled sets its depth to zero while keeping the shared program and original terminals. Optional-disabled sets only the new router budget to zero while retaining obligatory propagation. Original terminal execution and AG context remain active in every intervention.

Independent reconstructed checkpoints replay all full-model scores to a maximum mean-score discrepancy of 3.61e-12; see [replay.json](../../../../../archive/reports/direct_mil_gap/regulatory_priors/process_routing_v1/replay.json).
