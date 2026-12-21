# MIL graph and identity experiments

This follow-up uses the direct runner and the same paired seeds (123464, 123465, 123466) as [the four-model comparison](FOUR.md). The reference is joint Response64 with the reliability correction to residual retrieval. Each fit remains one model. The previous four scores stay fixed.

## Decisions before training

Use the existing three-seed Response64/Response64 (RR) and Control64/Control64 (CC) models as corners of a factorial comparison. The first letter describes the annotation-based identity supplied to teacher, student and proxy graph. The second describes the supervised features for predicting control fractions. All response targets and values remain fixed. Train RC and CR to distinguish the two effects. Each arm retrains its own cell teacher. The other three arms start from the RR recipe.

* **Complement**. Project Control64 onto Response64 with a FIT intercept. Add the unexplained coordinates at their natural scale to the student and proxy identity, standardize on FIT, and keep the RR teacher identity and auxiliary predictor. The sum assumes corresponding coordinate indices can mix. It tests this particular compression of complementary information.
* **Graph**. Each of two graph layers learns 64 additional coefficients. Where both groups have evidence, a bounded node-dependent offset changes the log odds of regulatory versus established relations. Start with zero offsets. Retain all edge masks and the original within-group attention.
* **Rank8**. Train a shared rank-at-most-eight linear correction from 6,766 annotations to 64 coordinates for query and donor. Keep the RR graph and teacher fixed in design. Start at zero correction and use a tenth of the main learning rate, weight decay and a penalty of 0.01 times mean squared coordinate displacement. Scale the projection by the square root of input width. Only the linear correction has the rank bound.

Keep the previous temperature, stopping, checkpoint selection, hiding, residual scale and inference-only donor reliability. Rank the five interventions and RR on mean TUNE Pearson Δ across seeds, retaining RR on ties. Report all on HOLD once locked. Separately test replacing the reliability estimate with variance measured outside the decoder basis on FIT cells in the two original models. Choose by RR TUNE and report the same rule on CC. No combinations, seed selection or HOLD-driven changes. This is exploratory work following earlier evaluations on this split.
