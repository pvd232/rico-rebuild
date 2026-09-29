# All-cell attention and normalization follow-up, 2026-09-29

User-approved follow-up to the cap-only384/all-cell probes. The retained aligned baseline remains mean HOLD0.5890486098108859. Prior all-cell mean HOLD0.5889570247030375. HOLD is authorized development selection, not an independent test; FIT alone fits parameters and TUNE is a broad consistency check. No FIT+TUNE refit.

Reuse verified run36531836692, including all202537 restored FIT cells, the unchanged64-D cell projection,210-D donor targets, decoder, shared176-D identity and all1427 donors. Controls10576, anchors, ridge encoder and Step03 remain unchanged. Teacher seed123460 and epoch25; student epoch16, LR0.001/metric0.003; scorerT0.2/family4. No new checkpoint, loss, or scorer sweep.

Before training, inspect pooling attention in the saved384/all-cell teachers. Added cells mean IDs absent from the original deterministic192-cell bag; this is separate from the5386 restored-population cells. Report added cell counts, their attention mass versus count fraction, effective cell counts and top1 mass for the288 perturbations with more than192 cells. The384-cell deterministic sample need not contain the192-cell sample: explicitly count original cells omitted. Replay every hooked key exactly.

Compare each trained teacher's full bag with its original192 IDs under that teacher's normalization. Recompute self-attention and pooling. For all-cell models this removes only added cells. For384 it can also restore original cells omitted by the384 sample; label that distinction. Pooling attention is descriptive, and removal measures sensitivity, not biological validity or technical noise.

Normalization arm changes only cell input centering/scaling: float64 moments of every valid cell in the saved all-cell input, then float32 normalized inputs, with padding excluded and kept zero. Verify every FIT cell appears exactly once and agreement with direct raw64 all-FIT normalization. Keep identical cell IDs, order, masks, architecture, initially seeded parameter tensors, optimizer, losses and updates. Do not reparameterize the initial first layer to cancel the normalization. Target standardization remains separate and unchanged.

First run paired canonical-seed123460 students for the saved all-cell teacher and the newly trained normalized teacher. Confirm any promising gain across student seeds123460/61/62 with the same teacher seed; do not claim independent teacher-seed replication. A replacement requires improved paired3-seed mean HOLD, mean TUNE at least baseline minus0.0015, exact baseline and fresh-process teacher/prediction replay, and complete cloud provenance. Report all completed HOLD results, including negative arms.

Execution is GitHub Actions on mantra-rico-l4 only, orchestrated with gh through Desktop Commander on the Mac. No local training. Reused artifacts are immutable; new normalization and teacher use separate paths.
