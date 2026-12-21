# Does the annotation graph benefit from more training?

## Plan

Run five configurations with seeds 123464, 123465 and 123466 through student epoch 16. Retain the 32-pass learning-rate schedule, 25 teacher warm-up epochs, one teacher update epoch per student epoch, 0.75 residual scale and inference-time reliability weighting. Score individual checkpoints on TUNE and HOLD together on the original host. Workers receive FIT and TUNE outcomes only. Report means of scores across seeds. No automated selection. This direct experiment runs outside VIPER.

| Arm | Perturbation identity | Graph proxy | Additional loss |
|---|---|---|---|
| base | Response64, fine-tuned | Fixed | None |
| control | Control64, frozen | Fixed | None |
| learn256 | Annotation SVD256, fine-tuned | Fixed | None |
| graph256 | Same as learn256 | Updated | None |
| mask256 | Same as learn256 | Updated | Masked FIT reconstruction |

The [previous study](ANNOTATIONS.md) provides the epoch-nine comparison for the first three arms. Compare graph256 to learn256 at epoch 16 to isolate refreshing graph neighbors and backpropagating through the retained similarities. Compare mask256 to graph256 to isolate direct supervision of that operation. All three SVD arms start with the same annotation-only FIT projection and direct interaction features. Training still uses measured FIT responses.

For each query in a FIT minibatch, mask every hidden donor, including the query. Use the current annotation cosine similarities to find the top 16 remaining FIT donors. Apply softmax at temperature 0.18 to those scores and take a weighted average of their observed 64-dimensional graph values. Minimize mean squared error against the query's detached observed value, divided by the average squared FIT value. Add 0.1 times that loss to the previous objective. This scale is a design choice. The additional target never enters the initialization or query features. The graph retains its existing 64-dimensional messages when the annotation width grows.

[wide.py](wide.py) creates a private copy of the ninth-epoch drivers. Run it with a fresh destination named arm, add its parent to PYTHONPATH, then use arm.final_fit for the two references or arm.raw_fit for the SVD variants. Use the corresponding scoring module with --arm and the prepared per-arm library. The runner keeps the validation logic for mask streams, prediction replay, annotation support, input hashes and teacher freshness.

## Gradient checks

A synthetic CUDA check with seed 1, 1,703 rows, 128 queries and 341 hidden donors returned 2,048 nonzero similarity derivatives, exactly 16 per query. All hidden donor derivatives were zero. Targets received no gradients. The gradient norm on the simulated 256-dimensional inputs was 0.00271839.

[Observed gradient norms](wide_gradients.json) record the first minibatch of epoch two for each seed. The initial letter g denotes graph256 and m denotes mask256. The last three digits are the seed suffix. Across seeds, the average similarity gradient norm increased from 0.000819 to 0.009687 with the auxiliary loss. The corresponding encoder norms were 0.003224 and 0.003595. The reconstruction head norms were both about 0.000264. This checks gradient flow at one point in training.

## Results

The 15 checkpoints reproduced their saved TUNE predictions within the scoring tolerance. For each seed, all five variants used the same minibatch and hiding streams for all 16 epochs. The three repeated arms matched all nine previous native TUNE scores exactly. The table reports mean Pearson Δ across three individual checkpoints after applying the fixed reliability weighting. No predictions were averaged across models.

| Model | TUNE at 16 | HOLD at 16 | HOLD at 9 | Change on HOLD |
|---|---:|---:|---:|---:|
| Response64 | 0.665515 | 0.629416 | 0.630275 | −0.000859 |
| Control64 | 0.664330 | 0.627295 | 0.626490 | +0.000805 |
| Annotation SVD256, fixed proxy | 0.665666 | 0.625716 | 0.624379 | +0.001337 |
| Annotation SVD256, learned proxy | 0.665552 | 0.625723 | — | — |
| Annotation SVD256, learned proxy and masked loss | 0.665841 | 0.626227 | — | — |

For each of the three duration comparisons, all three seeds moved in the same direction. The fixed-proxy SVD256 model improved for 159 of 272 HOLD perturbations. Its paired 95% interval was −0.001080 to +0.003734. The direction is consistent across training seeds, with substantial uncertainty across perturbations. Before reliability weighting, all three SVD arms had a higher average TUNE score at epoch 15 than 16. Longer training helped through this window, with no evidence for extrapolating that trend indefinitely.

## What did the graph learn?

Refreshing the SVD256 similarities alone changed HOLD by +0.000006 relative to keeping the proxies fixed. Adding masked reconstruction to the learned graph improved HOLD by +0.000504, with seed differences +0.000361, +0.000521 and +0.000629. The perturbation-paired 95% interval was +0.000082 to +0.000970. The gain over the fixed graph was +0.000510, with a wider interval of −0.000443 to +0.001433. All intervals use 20,000 perturbation resamples after averaging paired differences over seeds. They are exploratory, conditional on the three seeds and unadjusted for multiple comparisons.

| Checkpoint intervention on HOLD | Learned proxy | Learned proxy and masked loss |
|---|---:|---:|
| Standard prediction | 0.625723 | 0.626227 |
| Restore initial SVD similarities | 0.625716 | 0.626095 |
| Silence graph message | 0.613428 | 0.613617 |
| Fraction of original top-16 neighbors retained | 90.53% | 87.71% |

With both proxy maps reset to their initial similarities, the advantage of masked training remained +0.000380, about 75% of its original magnitude. Replacing the final similarities leaves the trained encoder, graph network, teacher and retrieval parameters intact. The result supports a training-mediated effect and cannot locate it in a single parameter block. Silencing the whole graph reduced the masked model's score by 0.012610. That comparison measures reliance on all graph information, including measured FIT values.

A direct follow-up would train the masked objective through the shared projection while keeping the main graph's donor similarities fixed throughout training. Match it against learn256 and mask256 at the same cutoff. That separates the value of auxiliary supervision from the benefits of changing neighborhoods during training. The [shared encoder study](SHARED.md) now reports this comparison.

## Evidence

The workers used the experiment source at 06ca2b6, before the concurrent paper-branch refactor. The code tarball SHA-256 was 4863089d34f5764b264bbf4620e6994be6a6668f1b549e8d57352e48583b70f4. The [score archive](archives/wide.zip) retains all training histories, generated library hashes, checkpoint digests, replay summaries and paired scores. SHA-256 is 9d67ac7b9ec3beb945025341171b2fa838c26f0720a61a0e76b5bf287575889e. The 15 checkpoint bundles were kept separately. Run [wide_report.py](wide_report.py) with the archive beside raw.zip and final.zip to reproduce [wide.json](wide.json).
