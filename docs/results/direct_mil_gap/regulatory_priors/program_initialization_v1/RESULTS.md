# Predictable program initialization: rejected at the FIT gate

The proposed rank-128 reduced-rank ridge initializer lost to the existing response-SVD initializer in all three identity-held-out FIT folds. Keep the current initializer. The prespecified gate failed, so no conditional joint training was run and no TUNE/HOLD truth was opened.

| Held-out FIT PD (higher is better) | Current response-SVD | Reduced-rank ridge | Uncompressed ridge |
| --- | ---: | ---: | ---: |
| Fold 1, 568 identities | 0.293749 | 0.285087 | 0.278915 |
| Fold 2, 568 identities | 0.275465 | 0.268185 | 0.263732 |
| Fold 3, 567 identities | 0.271016 | 0.262084 | 0.255564 |
| All 1,703 out-of-fold identities | **0.280082** | 0.271791 | 0.266076 |

RRR minus current: **-0.008291 PD**, conditional paired identity-bootstrap 95% interval **[-0.009239, -0.007379]**. The three fold differences were -0.008662, -0.007280 and -0.008932. The interval conditions on these fitted folds and does not capture refitting, seed or fold-selection variability.

## What the result says about the hypothesis

The intervention worked mathematically: RRR captured more of the training response energy predictable under the ridge objective (fold average **96.55% versus 92.59%**) and reduced the regularized training objective in every fold. Despite that, held-out PD and held-out MSE were worse in every fold. Aggregate MSE was 0.003158979 for RRR versus 0.003156872 for response-SVD.

This rejects the proposed better-initialization hypothesis at the fixed rank, grouping and penalty. The pattern is consistent with response-SVD providing useful regularization: it also beat the uncompressed ridge reference in every fold. Better training predictability alone did not identify gene directions that generalized better. It does not establish that every supervised subspace method or other regularization choice would fail; no further sweep is authorized by this protocol.

## Matched comparison

Both compressed arms used 128 directions, the same 2,981 grouped direct-membership features, default untrained activity parameters, depth zero, the same training identities and ridge penalty `0.01 * n_train`. Each fold rebuilt its gene basis and coefficients using only training responses. No intercept or centering, matching the current program initializer. The main predictor's 210-dimensional response basis and donor memory were not used in this screen.

RRR selected eigenvectors of `Y' K(K+lambda I)^-1 Y`; response-SVD selected eigenvectors of `Y'Y`. The uncompressed reference used the same ridge fit. No output-error target, teacher, response-trained predictor, routing or propagation was used. Existing graph grouping was held fixed and is response-free, although held-out membership covariates may contribute to it.

There were 1,404 identities with nonzero grouped activity and 299 with zero activity. Supported-identity PD was 0.339729 for response-SVD and 0.329672 for RRR. Both return zero predictions on the zero-support identities, whose PD is zero under the existing metric. These scores describe the standalone process map, not the full predictor's benchmark performance.

## Validation and execution receipt

- Independent whitened-primal versus dual RRR projector error: 1.86e-6; primal versus dual ridge coefficient error: 6.15e-6.
- Basis orthonormality checks passed; RRR regularized training objective was no worse than response-SVD in every fold.
- Downloaded per-identity scores reproduce all aggregate and fold PD values; identity partitions are unique and disjoint; archive and score hashes verified.
- Numerical runtime **4.549 seconds** on NVIDIA L4; Actions numerical step **7 seconds** including startup, within its 90-second cap. Peak CUDA allocation **521,089,536 bytes**. TF32 disabled, one CPU thread.
- Source: `eb90919ccf75c6d27b0935a0c4971dfc88224144`.
- [Successful run 36817445008](https://github.com/pvd232/rico-rebuild/actions/runs/36817445008), job `110225483574`.
- [Original artifact](https://github.com/pvd232/rico-rebuild/actions/runs/36817445008/artifacts/11141419770), SHA-256 `501cebc04336ed3996e86f810a3721ce90f66eb0c0aa6d642768571122337cd3`.

The frozen [protocol](PROTOCOL.md), compact [summary](../../../../../archive/reports/direct_mil_gap/regulatory_priors/program_initialization_v1/summary.json), detailed [screen receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/program_initialization_v1/evidence/screen.json), [per-identity scores](../../../../../archive/reports/direct_mil_gap/regulatory_priors/program_initialization_v1/evidence/per_identity_scores.npz), and [execution receipt](../../../../../archive/reports/direct_mil_gap/regulatory_priors/program_initialization_v1/receipt.json) accompany this result. Original fold receipts and numerical log are preserved in the artifact archive committed under `archive/evidence/original_artifact.zip`.
