# RICO MIL • Donor selection and response readout

21 December 2026. Exploratory direct L4 experiments, outside VIPER, based on RICO ac30ea892c4b3db188b3168cf7c5bad07060e132. This package contains the analysis and experiment scripts, digests, training histories and per-perturbation scores. Source tensors, cell observations and trained weights are excluded.

## Protocol

Each experiment uses the original RICO control bank, whitened transport with ε = 1 and the same 1,703 FIT, 82 TUNE and 272 HOLD perturbations. A score is the mean across perturbations of the Pearson correlation across the 5,000 genes of the predicted profile and the historical global-control response. The reported mean averages the three seeds 123464 through 123466. The deterministic signed-kernel baseline gives one unique prediction, repeated for table alignment.

The two parent models are the original conditioned Family64 reference and the Rank 8 residual correction on fixed annotation SVD256. The latter uses a frozen teacher, zero explicit teacher control inputs, 112 interaction coordinates, and 6,766 annotation columns. The experiments preserve the prepared FIT graph, cell geometry and donor memory. Available annotation features describe the query. The network retrieves measured information from FIT donors.

The first comparison ranked ten prediction rules by mean TUNE before the HOLD labels were restored. A second experiment used the selected TUNE pass of each fresh fit under the original stopping rule. The final lock recorded both experiments and excluded shuffled supervision from selection. The six model digests, original teacher key identities and minibatch stream hashes were checked before scoring. The response profiles of the original Family64 runs were recovered from the read-only disk copy. Rank 8 was replayed from the saved checkpoints. The audit compares both parents with their original per-perturbation scores.

## Inference interventions

- **Equal blend.** For each perturbation, center each parent prediction across genes, divide by its Euclidean norm and sum the two vectors. Averaging instead of summing gives the same Pearson score. This predicts direction. Recovering calibrated expression magnitude is a separate task.
- **Direct.** Keep Rank 8's selected query and its final donor probabilities W at the original 0.975 retrieval temperature multiplier. Use W times the full FIT global-response matrix Y. This bypasses coefficient compression, program activity and decoding together.
- **Matched.** Use W times the matched residual means M in place of Y.
- **Residual.** Retain the full Rank 8 prediction and add the orthogonal component of WY outside the 128-column decoder basis. For Q from a reduced QR decomposition of the basis, this addition is WY − (WYQ)Qᵀ. The nonlinear decoder may already produce some signal outside this span. This diagnostic can double-count some information.
- **Shift.** Add W(Y − M) to the original output. This uses a different correction from a regression on predicted control probabilities.
- **Signed retrieval.** Use linear kernel ridge on the FIT-standardized 6,766 annotations with a training intercept. Normalize the kernel by its mean training diagonal. Solve for signed weights using penalties 0.1, 1 and 10, then predict all 5,000 global responses. This is a stand-alone regression test. It does not isolate the sign constraint in the full network.

## Direct donor supervision

The TUNE blend gains motivated retaining the existing teacher and testing the final donor distribution separately. Both new arms begin with the same frozen teacher and fresh Rank 8 student initialization for each matched seed. The original coefficient, gene correlation, metric, teacher alignment, reconstruction and correction losses stay active.

1. Randomly split each FIT perturbation's matched response cells into disjoint halves using seed 20261221. These are halves of the original 239,844 FIT response cells. The matches were precomputed jointly, so the halves have separate cells and share preprocessing.
2. For each half remove the FIT mean profile, center within each perturbation over genes, and normalize to unit length. Average the matrix of similarities across opposite halves with its transpose.
3. Divide by 0.08 and mask the same donors as the student before softmax. The mask includes the entire query minibatch. Evaluate KL from these target probabilities to the actual student probabilities after the temperature multiplier. Weight rows by the existing FIT reliability and add 0.1 times the minibatch mean.
4. As a negative control, permute both axes of the target matrix with one fixed permutation from seed 2112 before applying the same masks. This retains structure and disrupts the association with the correct perturbation. No alternate temperatures or weights were screened.

## Statistical reading

The paired intervals resample perturbations 10,000 times after averaging seed differences per perturbation. They condition on the trained models and observed split and omit variation from resampling training, related perturbations and multiple comparisons. Results on these splits have motivated several experiments. Generalization to a new split remains untested. Comparisons with studies using different training populations require separate replication.

## Files

- README.md, summary.json, tune.csv and hold.csv give the findings, detailed comparisons and raw per-perturbation correlations.
- trial/predict.py replays Rank 8 and evaluates the inference rules. trial/build.py is the original isolated model builder. trial/run.py is the previous reference driver.
- prep.py constructs the two FIT halves. trial/relational.py implements cross-half supervision. trial/build_supervised.py and trial/train.py implement the new fits. trial/score.py checks the locked models and repeats TUNE before scoring HOLD.
- receipts/ contains the score arrays, recorded TUNE decisions, training configurations, hashes and histories. The training driver retains the internal name rank8 in both arms. The directory and spec tag distinguish donor from shuffle.
- Run python3 audit.py from the extracted archive with NumPy installed to reproduce the score tables and paired intervals. Training requires the original RICO prepared workspace, the prior frozen teacher checkpoints and the GPU environment.
