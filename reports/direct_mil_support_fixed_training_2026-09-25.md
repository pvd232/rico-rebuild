The support correction passed fresh training on all three seeds. Eight-epoch training reproduced the original parameter tensors and every recorded training-loss value exactly, while retaining the corrected TUNE/HOLD predictions. This confirms the gain comes from preventing unsupported inference features from reaching untrained input weights; retraining does not create an additional gain.

| Configuration | Mean TUNE Pearson Delta | Mean HOLD Pearson Delta |
|---|---:|---:|
| Original raw-prior MLP | 0.303989236 | 0.494579215 |
| Original weights with support correction | 0.335562899 | 0.551124052 |
| Fresh training with support correction | **0.335562899** | **0.551124052** |

Three seeds: 123460, 123461, 123462. Epoch 8 was fixed from the prior TUNE selection; there was no new epoch or hyperparameter search. HOLD improvement is **+0.056544837**, with descriptive crossed seed/perturbation bootstrap 95% interval **[0.042679645, 0.070978484]**. The canonical seed 123460 scores TUNE 0.337258540 / HOLD 0.549566239. HOLD remains a repeatedly observed development set.

Every parameter, every epoch's loss component, and every prediction field matched the original saved weights evaluated with the correction: maximum absolute difference **0.0**. All three models also passed fresh-process replay using the saved support mask. This result is specific to the rowwise MLP; features outside FIT can affect FIT through graph messages, so this mask rule is not automatically valid for a GNN.

The saved transform suppresses 2,051 normalized gene-family coordinates and six CORUM coordinates that are zero throughout FIT. It changes no FIT inputs. The mask must travel with the model: loading the original weights without this transform would reintroduce the defect.

The best archived legacy candidate remains **0.574701 mean HOLD**. The repaired raw-prior model is still lower by 0.023577; no production model is promoted, and 0.62 remains unmet. Control64 and heterogeneous experiments were paused while this qualification ran.

Independent code review inspected every new trainer and workflow line. Pass 1 found a P2 provenance defect: dependencies missing from the original manifest could silently evade source verification. That rejected snapshot was committed as `3c72b85b0fcfd576979977e4dc17c86388a5e4ee`. The repair requires every unchanged dependency to have a matching original identity, exempts only the explicitly new restricted metadata, and passed the focused counterexamples. Pass 2 approved source `c3c58deb47bdd2a80a682b53d0c21dd285e8bd0c`; the original trainer was not edited. The complete review is `direct_mil_support_fixed_training_review_2026-09-25.md`.

[GitHub Actions run 36170136669](https://github.com/pvd232/rico-rebuild/actions/runs/36170136669), job 108187380513, completed successfully on **mantra-rico-l4-regular-2**. Training, fresh-process verification, and cloud publication all succeeded. Viper revision `870881f356ce6981d76f504d76a9b15c772bb8aa2ef7a83863233a1811fc16e3` contains **67 verified files / 316,234,383 bytes**, under `experiments/direct_mil_press_graph/36170136669/`. The accompanying JSON contains results, provenance, support-mask audit, pretraining replay and publication receipts.
