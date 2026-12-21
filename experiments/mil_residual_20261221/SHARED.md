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

## What stays fixed

A query starts with a ranking of FIT donors from its annotation projection. Each minibatch still hides the query and other masked donors. The main regulatory graph uses the highest ranked eligible donors and their original similarities when filling missing values. The encoder can learn a better relationship without changing that particular ranking. The risk is that the main graph keeps borrowing from the wrong donors. The benefit is that the graph receives stable inputs while the encoder learns. Final response retrieval can still change.

In the masked loss, the current projection produces a separate ranking with live gradients. This separation lets us test whether learning to reconstruct observed graph values helps even when those new rankings never enter the main graph. The fixed versus dynamic comparison also changes the gradient path through the main scores, so the difference cannot be attributed to donor membership alone.

The process head maps 256 coordinates to 2,981 direct activities. Of 1,703 FIT genes, 1,404 have nonzero targets. We omit the other 299 from this loss. The shuffled control leaves 24 singleton rows in place. Another 166 rows map to equal vectors, so 1,214 covered targets actually change. This preserves target sparsity and makes the real versus shuffled comparison conservative where annotations coincide.

## Results on December 21, 2026

Nine independent L4 fits completed. Every row reports the arithmetic mean of three individual model scores at epoch 16. We evaluated TUNE (82 perturbations) and HOLD (272 perturbations) together. All numbers are Pearson Δ. We used no ensemble or automatic model selection.

| Identity and graph | Masked training | Process target | TUNE | HOLD |
|---|---|---|---:|---:|
| SVD256 fixed, archived | Off | None | 0.665666 | 0.625716 |
| SVD256 dynamic, archived | Off | None | 0.665552 | 0.625723 |
| SVD256 dynamic, archived | On | None | 0.665841 | 0.626227 |
| SVD256 fixed, aux256 | On | None | 0.665774 | 0.625835 |
| SVD256 fixed, real256 | On | Real | 0.665841 | 0.625828 |
| SVD256 fixed, perm256 | On | Shuffled | 0.665763 | 0.625841 |
| Control64, archived | Off | None | 0.664330 | 0.627295 |
| Response64, archived | Off | None | 0.665515 | 0.629416 |

### What did freezing cost?

With masked supervision, the fixed graph trailed the dynamic graph by 0.000391 on HOLD. The three fixed-minus-dynamic differences were −0.000358, −0.000981 and +0.000165. Without masked supervision the gap was only −0.000006. Masking helped more with a dynamic graph (+0.000504) than with a fixed graph (+0.000119). The means suggest that refreshing similarities and learning to reconstruct graph values may work together. The paired intervals leave substantial uncertainty about that interpretation.

| Matched contrast | TUNE change | HOLD change | HOLD 95% paired interval |
|---|---:|---:|---:|
| Real process minus masked only | +0.000067 | −0.000008 | [−0.000074, +0.000057] |
| Real minus shuffled process | +0.000078 | −0.000013 | [−0.000084, +0.000061] |
| Fixed minus dynamic, both masked | −0.000067 | −0.000391 | [−0.001321, +0.000577] |
| Masked minus unmasked, both fixed | +0.000108 | +0.000119 | [−0.000020, +0.000264] |

We averaged paired differences over seeds within each perturbation, then resampled perturbations 20,000 times with seed 1221. Intervals are conditional on these three seeds. Reused splits and multiple unadjusted comparisons make this exploratory.

### Did the shared encoder use process information?

The process head fit real targets better. Mean training cosine loss fell from 0.967 to 0.414 on real activities and from 0.990 to 0.654 on shuffled activities. Yet both controls matched the response performance of the real head. These results give little reason to add the head at this weight.

The weighted process gradient reached the projection. Its norm relative to the main MIL gradient rose from 0.93% to 3.99% on average between the first and last sampled minibatches. Its median gradient cosine with MIL was −0.020 across the 48 observations. The median masked gradient norm was 36.1% of the main gradient norm. This diagnostic samples only the first minibatch of each epoch. The head may absorb much of the learning. The study cannot establish that process information is generally unhelpful or that changing the loss weight would solve the problem.

### Reweighting the same donors after training

We added the signed activity cosine to the existing temperature-scaled logits, keeping the donor set fixed. The shuffled comparison permutes FIT donor activities. The zero adjustment reproduced primary scores within the stated [scoring tolerances](shared_score.py).

| Checkpoint | Real TUNE | Shuffled TUNE | Real HOLD | Shuffled HOLD |
|---|---:|---:|---:|---:|
| learn256 | 0.666233 | 0.665596 | 0.625763 | 0.625868 |
| aux256 | 0.666350 | 0.665700 | 0.625883 | 0.625990 |
| real256 | 0.666403 | 0.665768 | 0.625877 | 0.625983 |
| perm256 | 0.666337 | 0.665690 | 0.625891 | 0.625996 |

Real reweighting beat shuffled reweighting on TUNE and trailed it on HOLD across all four checkpoints. For aux256 the HOLD difference was −0.000107 with a paired interval of [−0.000351, +0.000110]. These checks share data and initializations. They provide no convincing evidence of a transferable advantage from this adjustment.

## Reproduction and provenance

The [training implementation](shared.py) is recorded in f4dbdcad and [scoring](shared_score.py) and [analysis](shared_report.py) in 8045e609. Run the following from the repository root, with both [shared.zip](archives/shared.zip) and [wide.zip](archives/wide.zip) present.

```sh
python -m experiments.mil_residual_20261221.shared_report > /tmp/mil-shared-report.json
cmp /tmp/mil-shared-report.json experiments/mil_residual_20261221/shared.json
```

The [full report](shared.json) preserves the seed scores, all contrasts, training losses and gradient diagnostics. The shared archive includes the underlying perturbation scores, training histories, process assignments, model and bundle digests, and replay records. Its SHA-256 is `3cb10deb69965d74e39ce4005987ad0fd399ffddcdce8f3a5d0a4fbd912d62ff`. The reference replay reproduced the prior scores exactly on both splits. Teacher initialization, basis, mask streams, input specifications and training cutoff matched the archived reference by seed. Each new arm had identical initial MIL and masked gradient norms within seed.

The nine full checkpoint bundles were verified independently on the scoring VM and in the project workspace under `milshared-1221-1429/weights`. Git contains their checksums and the score archive. All nine temporary workers, their disks and live staging and recovery objects were removed after verification. The scoring VM remained in place.
