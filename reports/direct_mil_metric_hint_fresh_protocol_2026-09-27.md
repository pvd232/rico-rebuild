# Fresh feature distillation and exact continuation

The user authorized a sustained push for fresh initialization preserving approximately0.58HOLD. Broad FIT function distillation reached0.5794152322 with random_broad1 at epoch96. A diagnostic applying the old scorer to this fresh model's queries yielded0.5791463768, so restoring that scorer did not recover the baseline. The residual gap is primarily in the fresh query function in this diagnostic, not an isolated loss of the old score formula. The diagnostic is not a proposed deployed model.

## Four arms

| Arm | Starting point | Added hint weight | Learning rate | Phase length |
|---|---|---:|---|---:|
| continue_broad1_lr1 | Verified fresh-run epoch96 | 0 | 1e-4 | 96epochs |
| continue_broad1_lr3 | Same verified epoch96 | 0 | 3e-4 | 96epochs |
| fresh_hints01 | Fully fresh random student/GNN and orthogonal metric | 0.1 | 1e-3/3e-4/1e-4 over three32epoch stages | 96epochs |
| fresh_hints1 | Identical fresh initialization | 1 | Same | 96epochs |

Continuation restores model, AdamW moments, minibatch RNG and augmentation RNG from the immutable random_broad1_e96 training state. Each branch loads its own copy so optimizer moments cannot be shared/mutated across branches. This continues a model originally initialized from random weights, not the historical trained student. Fresh hint arms load no trained inference weights and reproduce the previous random student/GNN and orthogonal metric initialization exactly.

Save each phase's initial checkpoint and phase epochs8/16/32/64/96, plus the original frozen baseline:25checkpoints. Continuation absolute epochs are96/104/112/128/160/192. Save optimizer/RNG states at evaluated trained checkpoints.

## Hint objective

The frozen original student supplies five internal forward representations: graph output64, first Linear output256, first LayerNorm output256, second Linear output256, and query projection before normalization128. Ordinary forward hooks observe these values without changing computation. Student representations are live; teacher targets are detached. No teacher parameter value is copied into the fresh student.

For each representation, divide its MSE by the fixed FIT mean squared teacher activation, floored at1e-4, then average across the five. This supplies structural information about the function between FIT examples, beyond the final angular query and donor distribution. It is stronger distillation from the old predictor; it is not independent rediscovery of that predictor.

All arms keep the broad1 FIT-only inputs: four synthetic examples per real query, independent noise scaled by1FIT coordinate SD on descriptors and unknown graph-node seed/text. Observed graph nodes, edges/weights and donor features/values remain unchanged. The frozen oracle supplies targets on the exact same synthetic inputs. No observed-response label is assigned to a synthetic query. No HOLD/TUNE features, predictions or targets enter optimizer updates.

Loss=0.5*(real query cosine loss+synthetic query cosine loss)+0.5*(real donor KL+synthetic donor KL)+hint_weight*0.5*(real hint loss+synthetic hint loss). KL direction is oracle||student with matching FIT self-exclusion. No response loss or matrix penalty in these four arms. KL weight1. AdamW encoder decay1e-4, scorer decay0, real batch128, clip5.

Teacher, raw FIT keys and response values, descriptors, graph construction/seeds, decoder, predicted controls and readout remain fixed. Inference is one student/GNN and one learned full192D metric with learned temperature, with no separate fixed Family64 cosine logit and no oracle required. Family64 remains an input. This is fresh inference distillation, not fresh joint response-teacher training.

## Verification

Verify the preceding source and continuation-state digest; original frozen baseline; exact fresh initialization; hook/no-hook prediction equality; zero-hint objective and gradient equivalence to the preceding broad implementation; finite nonzero hint gradients through the GNN and student; and no gradients into the oracle. Check zero-step continuation prediction parity. In a new process, replay every saved checkpoint and regenerate reference probabilities, query targets, five hint arrays, hint scales, and both initializations. Verify the continuation artifact against its original manifest and all cloud files after publication.

HOLD remains the user-directed development selection criterion; TUNE diagnostic. No ensembles or alternative scoring population, no independent-test claim. Original freeze/pointer remain unchanged while a concrete fresh candidate is evaluated.
