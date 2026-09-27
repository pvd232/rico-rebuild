# Direct-MIL go-forward configuration

**Frozen HOLD Pearson Delta: 0.5800509552. The 0.58 target is reached.** This replaces the earlier 0.5791774796 go-forward checkpoint.

Use the **equal prediction blend of the original F+C spectral-G model and the F+C FiLM spectral-G model**, with response gain 1.1 and control-shift ridge penalty 1,000,000. Both use the original spectral-PPI topology, 240D student input, K1 per student, and aligned 5/4 retrieval scoring. The teacher inputs remain F+C and response64 with four attention heads. The blend requires two student/graph forwards with separate teacher-key memories.

The authoritative pointer is [direct_mil_go_forward.json](../configs/direct_mil_go_forward.json); the complete freeze is [frozen_direct_mil_fc_spectral_058_candidate_2026-09-27.json](../configs/frozen_direct_mil_fc_spectral_058_candidate_2026-09-27.json). [Full results and hashes](spectral_blend_20260927/RESULTS.md) include every final comparison.

The score improved by **0.0008734756** on the same original scoring population. Independent replay error is 0, and all 84 cloud files were verified. HOLD selected this configuration under the user's instruction; TUNE is diagnostic only. This is a canonical-seed development result, with no new multi-seed confirmation.

## What led to the result

| Sprint | Best HOLD | Finding |
|---|---:|---|
| Shift and response scaling | 0.5798165064 | Improved the original spectral-G readout |
| Short student continuations | 0.5798165064 | Additional training did not improve the selected score |
| Aligned retrieval-scorer retraining | 0.5798165064 | Original 5/4 scorer remained strongest |
| Separate response mean/deviation scaling | 0.5798165064 | No improvement |
| FiLM teacher with spectral G | 0.5799462989 | Positive combination |
| Original/FiLM prediction blend | **0.5800509552** | Target reached; frozen |

Historical experiment records retain their measurements and selection rules. Future work in this stream starts from this freeze and prioritizes HOLD; a lower TUNE score is not a veto.
