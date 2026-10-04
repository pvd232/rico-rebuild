# Matched projection release and plain-cosine probe

Authorized follow-up to the negative learned-fusion closeout. Preserve the exact0.588050 input contract, source coverage,176-D student, restored response SVD/donor values/decoder, cluster control predictor and gene shift. Pending global source-identifier corrections remain separately disclosed. All numerical work is GitHub Actions on mantra-rico-l4.

First evaluate plain cosine on the original projected first144 coordinates and all176 coordinates, with the previous common-identity teacher and frozen student. Use TUNE to select the view before new fitting. Keep T0.2, biological weight4 and1427 donors. This directly tests the user's suggested same-form similarity baseline without adding another learned metric.

Then run three matched source-encoder/student training arms at checkpoints8/16: fixed affine projection; the exact same initial affine made trainable; a fresh small288->128->176 GELU projection with no ridge/PCA response mapping. All share FIT input standardization, coordinate dropout0.1, AdamW weight decay0.001, and two-pass symmetric donor-KL consistency weight0.05. Encoder lr3e-5; student/projection lr3e-4. Core loss remains coefficient MSE1 + correlation0.2 + teacher cosine1. No arbitrary donor-entropy target or new value head.

Every consumer sees the same current176 biological identity. Teacher weights are frozen during joint training; FIT donor keys refresh at each epoch and saved checkpoint. The nonlinear arm needs a separate10epoch FIT teacher-conditioning fit on its initial identity, because replacing that input randomly while retaining an incompatible query tower would confound the result. Its teacher change is explicit; the fixed-vs-unfrozen comparison shares the exact teacher checkpoint and initial function.

The source encoder and projection/student are differentiable under deployment retrieval. The nonlinear identity, similarity and teacher conditioning consume no response-ridge/PCA projection. Existing source PCA preprocessors and fixed response/control regressions are outside this intervention. Fixed and unfrozen initial outputs must match exactly. The folded affine implementation's rounding difference from the original staged float32 pipeline is measured, while the mandatory0.588050 replay remains exact.

Review gates before dispatch:

- Compare reimplemented core retrieval loss against the canonical loss exactly; assert self-donor mass zero.
- Assert gradients reach the encoder in all arms, the affine only when unfrozen, and the nonlinear projection.
- FIT rows alone fit normalization, nonlinear output scaling, teacher and optimizer updates. TUNE chooses the cosine view/checkpoint only.
- Freeze all new predictions and hashes before opening HOLD response truth. Every completed checkpoint reports HOLD.
- Recompute teacher keys from final encoder/projection state before scoring and verify the entire chain in a fresh process.
- Two checkpoints per arm, no automatic grid. Continue at most one promising branch after inspecting the first screen; otherwise stop.
