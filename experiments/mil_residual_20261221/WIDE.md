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
