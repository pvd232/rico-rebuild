# Shared annotation encoder with fixed regulatory proxy scores

## Protocol

This direct experiment follows the [review](SHARED_ENCODER_REVIEW.md) with three seeds (123464, 123465, 123466), sixteen student epochs and the previous 32-pass learning-rate schedule. All nine fits use separate L4s. The original scoring host evaluates TUNE and HOLD together, with no automatic checkpoint or model selection. The training workers receive FIT and TUNE outcomes only. The experiment runs outside VIPER, like the matched [wide sweep](WIDE.md).

| Arm | Masked FIT loss | Process supervision | Role |
|---|---|---|---|
| learn256 | Off | None | Archived fixed-proxy reference |
| aux256 | 0.1 | None | Separates auxiliary supervision from changes in graph neighborhoods |
| real256 | 0.1 | 0.01 on true activities | Tests supervised sharing |
| perm256 | 0.1 | 0.01 on shuffled activities | Controls for additional capacity and auxiliary gradients |

The primary comparisons are real256 minus aux256 and real256 minus perm256. Compare aux256 against the archived mask256 to check the cost of freezing proxy scores during training. All primary evaluations keep the optional process adjustment off. Secondary evaluations reweight the same donors with real and shuffled process cosines.

[shared.py](shared.py) generates a private package from the existing wide scripts. From the repository root run `python -m experiments.mil_residual_20261221.shared /path/to/arm`, then use the generated `python -m arm.raw_fit WORKSPACE OUTPUT SEED ARM` from its parent. The exact staged code archive has SHA-256 `54b21fbe56c28f608e109f196cad79b3b936fd16b79e46f70e1f33b8949d6b7a`. The data are the previous stripped FIT inputs. No Response64 or Control64 targets initialize the student. This is supervised response prediction.

The main graph retains its initial SVD256 similarities and applies the current donor exclusions. The auxiliary path recomputes scores from the clean, trainable projection. It predicts the detached 64-dimensional observed graph values using the top 16 eligible FIT donors at temperature 0.18. The process head receives the same clean projection. It predicts signed, normalized, depth-zero process activity before expression fitting. We permute complete covered FIT targets within exact nonzero-count strata using a seeded rotation. Singleton strata stay in place. Head initialization uses a separate random stream. All three arms retain the original process decoder and trainable final MIL retrieval.

Each fit records the input and initialization digests, assignment, coverage, raw losses and weighted gradient norms and cosines for the first minibatch of every epoch. The checkpoint retains training parameters for auditing. The scorer discards the auxiliary head before prediction.
