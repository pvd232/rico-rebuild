# Donor-distribution KL experiment, September 27, 2026

User-authorized short follow-up to the learned-metric panel. Replace its matrix displacement penalty with a penalty on changes in donor probabilities. The epoch-17 F+C FiLM + original spectral-G freeze remains the initial model; no new upstream inputs, response correction or ensemble.

## Matched panel

Four eight-epoch arms, evaluated at 1/2/4/8 epochs, plus the frozen baseline (17 saved checkpoints): metric-only with KL0.1 and KL1; joint metric/student with KL0.1 and KL1. The prior matrix-penalty controls are reused from completed, independently replayed run36359872005. Their receipts and input artifacts are verified against the repository, and the previous scorer source hash, context tensors, graph, parent student and readout must match exactly. No duplicate training of those controls is needed.

All variants use the identical shared192D scorer from that run: W=(diag(exp(d))+U@V.T)@W0, rank8 update, normalized query/donor projections and positive learned temperature. W0=diag(sqrt(5)*I128,2*I64), tau0=1/9. Both projections receive gradients; original teacher keys and raw donor coefficient values remain fixed.

## Fixed training reference and objective

Before any adaptation, run the frozen epoch17 student on FIT with self-donors masked. Save its donor log probabilities and probabilities, detached. This reference is never refreshed. It uses the parent's descriptors/graph inputs and does not directly read the query target to construct a reference score. The original graph query-response exclusion is inherited; the prior upstream descriptor cross-fitting limitations remain unchanged.

Loss = raw coefficient MSE +0.2*(1-coefficient correlation) +1-cos(q128,teacher_key128) +lambda*KL(reference||learned). The old matrix-proximity penalty is removed, not added alongside KL. The frozen-student identity term is constant. KL is an average over queries of the sum over valid donors. Both target and live distributions exclude the same FIT self-index. Reference and live log-softmax use float64 for stable near-zero KL; masked self log terms are replaced by zero before multiplication. Predictor weights and response computation retain the original float32 implementation.

Training keeps the prior seed123460, shuffle seed123489, fresh AdamW encoder LR1e-4 WD1e-4, scorer LR1e-3 WD0, batch128, clip5. Teacher, donor values, descriptors, graph topology, predicted controls, decoder, response gain1.1, shift ridge1e6 and scoring population stay fixed. The inference architecture is unchanged; the reference bank is only a training artifact.

## Review, diagnostics and completion

Verify parent and control provenance; original baseline parity; each model's initial coefficient parity; near-zero KL(reference,reference); strictly positive KL after perturbing valid logits; and the analytic gradient (p_live-p_reference)/batch_size. Check zero self-donor weights and self-logit gradients, detached reference tensors, and finite nonzero gradients through both projections, temperature and the joint encoder. Frozen encoders must remain byte-identical after fitting.

Save per-term FIT losses and raw KL (multiply by the declared lambda to obtain the weighted contribution). Save HOLD/TUNE, donor effective count, top10 overlap, total variation and KL versus frozen donor distributions, projection movement, and every checkpoint/prediction. Compare all four trajectories with the verified prior controls and baseline. A result that only preserves the starting model should be described as preservation, not a learned gain.

HOLD is the user-directed development criterion; TUNE is diagnostic. This is one seed and no independent-test claim. Fresh-process replay must reproduce all17 checkpoints and regenerate the FIT KL reference from the frozen parent. ViperCloud publication checks both gates and verifies all files. No GitHub artifact upload because the repository quota is exhausted. The production freeze/pointer is retained pending interpretation of this bounded experiment.
