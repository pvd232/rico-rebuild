# Frozen Direct-MIL 0.58 result

> **Current decision:** Ensembles are prohibited. The previous ensemble is excluded from go-forward selection. See [the authoritative single-model decision](../DIRECT_MIL_GO_FORWARD.md). Historical measurements below are retained.

**HOLD Pearson Delta: 0.5800509552.** This is +0.0008734756 above the user-selected 0.5791774796 checkpoint and 0.0000509552 above the requested 0.58 threshold. TUNE is 0.3480378566, recorded diagnostically.

The selected model averages the predicted response coefficients from the original F+C spectral-G student and the F+C FiLM spectral-G student with equal weights. The response gain is1.1 and the FIT-fitted control-shift ridge penalty is1000000. Both students retain K1, 240D input (Family64 + standalone PPI112 + original spectral G64), and the same aligned 5/4 scorer used during training. Both teachers use response64, latent128, four attention heads and F+C identity conditioning.

The FiLM teacher scales the response-cell embedding by a learned function of F+C before adding the identity embedding. Its student and graph were trained together for 16 epochs against that teacher. The original component is the exact previously selected checkpoint. Serving uses two graph/student models and their corresponding FIT teacher-key memories; response cells and teacher forward passes are not required at inference.

## Matched comparison

| Configuration | HOLD | TUNE |
|---|---:|---:|
| Previous frozen spectral G, shift1000/gain1 | 0.5791774796 | 0.3480774938 |
| Original teacher, shift 1,000,000/gain 1.1 | 0.5798278859 | 0.3475507473 |
| FiLM teacher, shift 1,000,000/gain 1.1 | 0.5799592862 | 0.3483182378 |
| Equal prediction blend, shift 1,000,000/gain 1.1 | **0.5800509552** | 0.3480378566 |

Six neighboring mixture/gain settings exceeded 0.58. The best single-model endpoint reached 0.5799592862. This freeze therefore contains the two-model blend.

## Reproducibility and scope

All 22 final readouts, both teacher-key memories and the selected predictions reproduced exactly in a fresh process (maximum error 0). The original baseline also reproduced exactly. All 84 cloud files (118,503,480 bytes) were verified.

HOLD was used for configuration selection, as directed. This is an observed development score on the original frozen scoring population, from canonical seed 123460. It is not an untouched-test or multi-seed claim. All fitted neural weights, response representations, graph inputs, means and shift coefficients use FIT data; the original control predictor and upstream scoring truth remain fixed.

- Frozen configuration: [frozen_direct_mil_fc_spectral_058_candidate_2026-09-27.json](../../configs/frozen_direct_mil_fc_spectral_058_candidate_2026-09-27.json).
- Go-forward pointer: [direct_mil_go_forward.json](../../configs/direct_mil_go_forward.json).
- Executed blend/replay source: `e91715e43dc02b0300d3abd67c9069ba2fca8fa4`.
- Successful run: [36304194670](https://github.com/pvd232/rico-rebuild/actions/runs/36304194670).
- ViperCloud revision: `5fa597294e81980abab753edc9af201574008cc9ab79792f33c7bbb1fa10dadc`.
- Artifact prefix: `experiments/direct_mil_spectral_blend/36304194670-1/`.
- Readout parameters SHA256: `e3e2cef54c18f43f490bb91382919a9bb77d2effbda9632afd7510d159fa492b`.
- Original student SHA256: `8aaf98ef8ec01467c0df6f1a5d6a174d2b47a117b85c88f86e395aba1674f904`.
- FiLM student SHA256: `bc53cd90b1eb90d4fe3db7519b7ae1ec87144262560d11000c2db0334475c60a`.

## Complete final panel

| FiLM weight | Response gain | Shift penalty | HOLD | TUNE |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1000000 | 0.5797880374 | 0.3476407144 |
| 0 | 1.1 | 1000000 | 0.5798278859 | 0.3475507473 |
| 0 | 1.2 | 1000000 | 0.5798165064 | 0.3474403819 |
| 0 | 1.3 | 1000000 | 0.5797766529 | 0.3473235904 |
| 0.25 | 1 | 1000000 | 0.5799429434 | 0.3479159717 |
| 0.25 | 1.1 | 1000000 | 0.5799804179 | 0.3478205286 |
| 0.25 | 1.2 | 1000000 | 0.5799673828 | 0.3477060157 |
| 0.25 | 1.3 | 1000000 | 0.5799263503 | 0.3475859884 |
| 0.5 | 1 | 1000000 | 0.5800147952 | 0.3481379026 |
| 0.5 | 1.1 | 1000000 | 0.5800509552 | 0.3480378566 |
| 0.5 | 1.2 | 1000000 | 0.5800371235 | 0.3479199013 |
| 0.5 | 1.3 | 1000000 | 0.5799956206 | 0.3477972175 |
| 0.75 | 1 | 1000000 | 0.5800072755 | 0.3483074066 |
| 0.75 | 1.1 | 1000000 | 0.5800431343 | 0.3482035782 |
| 0.75 | 1.2 | 1000000 | 0.5800293262 | 0.3480828411 |
| 0.75 | 1.3 | 1000000 | 0.5799880298 | 0.3479580430 |
| 1 | 1 | 1000000 | 0.5799227444 | 0.3484250754 |
| 1 | 1.1 | 1000000 | 0.5799592862 | 0.3483182378 |
| 1 | 1.2 | 1000000 | 0.5799462989 | 0.3481953401 |
| 1 | 1.3 | 1000000 | 0.5799058653 | 0.3480689373 |
| 0 | 1 | 1000 | 0.5791774796 | 0.3480774938 |
| 1 | 1 | 1000 | 0.5792246572 | 0.3488640340 |
