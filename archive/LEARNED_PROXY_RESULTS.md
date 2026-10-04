# Learned graph proxies: results and interpretation

Both parallel L4 jobs completed successfully. Launch revision: `c45b234cd5342c20cd6e3c8e893d62e399f549b0`. Seed 123464. [Methods and diagrams](LEARNED_PROXY_METHODS.md) · [Implementation review](LEARNED_PROXY_CODE_REVIEW.md) · [Actions run](https://github.com/pvd232/rico-rebuild/actions/runs/37185714615) · [Draft PR12](https://github.com/pvd232/rico-rebuild/pull/12).

## Scores

| Model | Selected TUNE | HOLD | Selected / completed passes | Time to scores |
|---|---:|---:|---:|---:|
| Promoted baseline | 0.6646036563 | 0.6210926288 | 6 / 9 | Historical reference |
| Fixed annotation proxies, unified176 | 0.6394668798 | 0.5972140087 | 11 / 14 | 464.37s |
| Learned graph proxies, unified176 | 0.6344937030 | 0.5964977159 | 13 / 16 | 519.19s |

Both new arms stopped on TUNE plateau. HOLD was scored after checkpoint selection. The fixed control exactly reproduces the previous unified176 experiment, including its selected and completed pass counts.

The learned intervention did not improve prediction scores. It remains 0.024594913 below the promoted baseline on HOLD. The promoted baseline is unchanged.

## Paired uncertainty

Differences are learned minus fixed, pairing identical perturbations and truth arrays:

| Split | Mean difference | Perturbation-bootstrap95% interval | Identities |
|---|---:|---:|---:|
| TUNE | -0.004973177 | [-0.009701330, -0.000659521] | 82 |
| HOLD | -0.000716293 | [-0.003404844, 0.001878946] | 272 |

These intervals use 10,000 perturbation resamples, seed 20261003. They describe identity-level uncertainty conditional on these trained models; they do not estimate training-seed variability. TUNE also selected the checkpoints. HOLD provides no convincing evidence of improvement or degradation relative to the fixed-proxy control.

## What changed in the learning process

At the same training pass 13 and under identical hidden-response masks:

| Proxy reconstruction diagnostic | Fixed | Learned |
|---|---:|---:|
| Masked response64 MSE | 0.821132766 | 0.736581539 |
| Eligible-donor-mean MSE | 0.941242702 | 0.941242702 |

Learned proxies reduce this training reconstruction MSE by approximately 10.3%. The implementation gates verify that proxy supervision reaches graph annotations and, after the inherited zero projection receives its first update, the final prediction objective reaches the proxy head.

Thus the new function is active and improves its FIT training objective. That improvement did not produce a better selected TUNE or HOLD prediction score. This does not establish that proxy quality is irrelevant: the reported proxy MSE is a training diagnostic, and the experiment jointly changes similarity learning, support from top16 to all eligible donors, and the auxiliary objective. It does show that this particular intervention does not recover the earlier performance loss.

## Execution and review evidence

- Both arms register 4,795,344 trainable parameters and have identical full initial model states. The fixed head remains unused.
- All 39 common teacher epochs and 14 common query/mask streams match exactly; the input manifest matches.
- Both selected checkpoints passed CPU shape, finite-value, basis, epoch, and input-hash checks.
- Saved predictions independently reproduce every reported TUNE/HOLD score.
- CUDA verification passed masking, dense attention output/gradient equivalence, optimizer coverage, both live gradient paths, and strict state-dict replay.
- Training peak allocated GPU memory: 12.95GB fixed and 13.59GB learned. The full 1,703-query autograd pack exceeded L4 memory; inference alone fit at 20.40GB. Inputs and the full biological graph stayed resident throughout.
- No Viper upload or publication ran. Selected models, snapshots, and predictions remain on their respective VMs under `/home/machina/rico-learned-proxy/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/`. Compact receipts are in GitHub and Actions; no full cloud-preservation claim is made.

[Machine-readable paired review](archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/learned_proxy_20261004_review.json).
