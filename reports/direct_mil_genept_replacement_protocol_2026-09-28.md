# GenePT replacement experiment

Authorized by the user September 28, 2026: remove the existing graph GenePT path when testing alternative placements. This is a replacement experiment, not another stack of text inputs. The frozen go-forward receipt is unchanged.

Five arms, two teacher seeds (123460/123461) crossed with two student seeds (123460/123461), teacher15 and student32. Save epoch0/16/32; epoch32 is primary and16 diagnostic. No epoch or best-seed reselection. Fresh teacher and student parameters; measured FIT supervision only, no previous predictor outputs/keys as targets. Teachers are freshly trained once per seed and shared across matched arms, then frozen. Keep full fading teacher anchor, fixed response64 bags, original spectral-PPI neighborhoods,20% donor withholding, full alignment1, exact auxiliary decoder ridge.01/weight.1, W rate.03, W Gram penalty.1 and existing learned-temperature schedule.

| Arm | Sole GenePT entry point |
|---|---|
| reference | Existing zero-initialized64x64 graph text projection, added only to unknown nodes |
| no_text | None; graph text module removed |
| concat | Root GenePT64 appended to existing240D student input, producing304D; old graph text module removed |
| film | Root GenePT64 mapped to gamma/beta on the final student hidden state before the query head; old graph text module removed |
| scorer | Shared normalize(Wu+At) on queries and donors, u=[normalized query/key128, normalized Family64]; old graph text module removed |

All arms retain identical fixed FIT-PCA standardized GenePT64 values where used. New paths consume only root gene text. Missing embeddings remain zero. The concat extra columns, bias-free FiLM map, and bias-free192x64 scorer map start at zero; unchanged parameters are exactly matched. New student paths follow the original student LR and weight decay1e-4. Scorer A follows the metric LR.03 with no optimizer decay. Retain .1||W.T W-I||F^2/192 and add .1||A||F^2/192 only for the new scorer map, anchoring its contribution to zero without choosing a new penalty coefficient. Log its contribution separately; the W penalty is unchanged.

The comparison isolates placement plus its necessary architecture/parameterization; it is not parameter-count matched. A consumes the same standardized text coordinates, not a separately refitted embedding. The scorer changes both donor and query projections, with gradients through both live transforms. No student gradient may reach the teacher. Raw teacher keys, raw donor coefficients, upstream descriptors, graph selection and weights, and final readout remain fixed.

Preflight: exact one-step reference parity; neutral initial prediction in every arm; old text_projection absent in all replacement models; finite nonzero new text gradients by second update; no dependence of replacement graph states on neighboring-node text; scorer/no_text student independent of all text; hidden-response poison checks; both shared scorer sides differentiable; teacher gradients absent. Baseline endpoints must reproduce archived locked scores within1e-7 and common FIT loss within1e-6 before proceeding to replacements. Log every epoch's raw/weighted alignment, reconstruction, retrieval, W regularization and A regularization plus text-gradient norms by objective and text weight magnitude.

A candidate qualifies for a third-teacher/two-student confirmation at fixed32 only if its four-pair mean HOLD gain is at least.0002, at least3/4 matched pairs improve, and its worst HOLD is no more than.0001 below the reference worst. Confirm qualifying alternatives together with reference and no_text. Also compare every replacement with no_text to distinguish useful text from gains due to removing the old injection. Report HOLD and TUNE, fixed-endpoint pairs, and seed sensitivity; HOLD is adaptive development data. No ensembles or automatic frozen-pointer changes.

Run on the authorized L4 using GitHub Actions. Temporary outputs go to /dev/shm because root disk is nearly full; publish every checkpoint/input/log and verify hashes in ViperCloud before completion. Replay all saved predictions, teacher keys, losses, diagnostics and exact auxiliary readouts in a fresh process. Archive JSON/CSV reports and immutable source/run/checkpoint receipts in the repository.
