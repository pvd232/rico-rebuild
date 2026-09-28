# Next Direct-MIL experiments after donor withholding and ridge calibration

Scope: the current fresh teacher–student stream. These are proposals, not measured gains. Preserve single-model deployment, observed-response supervision, full fading 128D teacher anchor, original spectral-PPI graph, fixed teacher 15/student 32 endpoints, and matched seeds. HOLD is adaptive development data and TUNE must also be reported.

## 1. Learn how much to trust each graph neighbor

Source: `GraphStudent` in `src/rico/experiments/direct_mil_graph_probe.py`. Its message transform and GenePT projection are learned, but its root/child PPI weights are supplied by the fixed graph and every unobserved-node update shares one scalar alpha. Observed FIT child nodes are clamped; unknown nodes use KNN response proxies with a text addition. In the current episodic training, withholding changes which neighbors are observed versus imputed.

First test a small gate for each receiving node, using its descriptors and available-neighbor coverage/confidence, initialized to the current alpha. Keep graph topology, fixed PPI weights, message transform shape, and observed-node clamps unchanged. If useful, a second ablation can learn normalized edge corrections on the same candidate graph using PPI similarity, node descriptors, observed flags, and surviving-KNN proxy uncertainty. Do not change both mechanisms in the first test.

The question is whether a reliable measured neighbor should have the same influence as an uncertain proxy. Uncertainty features must be recomputed from visible donors under each episode; hidden response values cannot inform a gate. Attention weights need not be mechanistic or causal explanations. Dynamic graph attention is an established mechanism, but improvement here is an untested hypothesis. Primary reference: Brody et al., *How Attentive are Graph Attention Networks?*, https://arxiv.org/abs/2105.14491; Veličković et al., *Graph Attention Networks*, https://arxiv.org/abs/1710.10903.

## 2. Withhold related donor groups

Random withholding now improves all six matched seed pairs on HOLD and TUNE. It does not establish how well the student handles missing close biological relatives. Construct fixed FIT-only groups from biological priors or the spectral interaction graph, without HOLD/TUNE responses. Compare random masking with group-correlated masking at the same expected donor budget. Every query remains excluded from retrieval, graph clamps and KNN proxies; retain a minimum number of usable donors. Log surviving nearest-neighbor coverage to distinguish a harder task from an accidentally impossible task.

This isolates the missing-neighbor pattern rather than increasing mask fraction. Begin with a matched small panel, not a grid of group definitions and rates. The risk is removing the very signal deployment normally has; stronger masking is not automatically better.

## 3. Resample actual teacher response cells

Source: `setup` in `direct_mil_fresh_response.py` selects up to 192 evenly spaced rows once per FIT perturbation, projects those rows to response64, and stores one fixed bag. Subsequent epochs reuse it.

First measure within-perturbation teacher-key variation under repeated cell subsampling, alongside between-perturbation distances and retrieval changes. Distinguish sampling noise from genuine changes in cell-state composition. If substantial, compare fixed bags with fresh bags sampled from the available FIT cells each epoch. Keep the bag size, all current losses, and anchor schedule unchanged initially. Only consider a weak same-perturbation agreement loss if resampling alone fails. Match cell-state proportions where feasible so consistency does not erase legitimate heterogeneous responses.

This differs from the previously unsuccessful Gaussian noise on student descriptor inputs. It acts on actual observed response-cell sampling. At deployment keep one teacher bank and one student; no averaging of trained predictors.

## 4. Normalize response coordinates using measured reliability

Source: `direct_mil_fresh_response.py` computes response64 scaling from the across-perturbation coefficient means, then applies it to individual-cell projected responses. This does not explicitly account for within-perturbation cell noise. A coordinate with low between-perturbation variance can receive a large scale factor even when its cell-level variability is substantial.

Measure per-coordinate split-half reproducibility and within/between-perturbation variance using FIT cells, controlling for cell count. If unreliable axes are amplified, test a single noise-aware scaling of the teacher response64 inputs, with the existing 64D basis and full 128D anchor target unchanged. Freeze this scaling from FIT; no HOLD/TUNE statistics. This may be redundant with the learned input layer, so do the diagnostic before another training panel. Do not denoise donor targets or redefine the control state in the same experiment.

## Priority and decision discipline

Start with the node gate and grouped withholding. Cell-resampling and response-coordinate reliability diagnostics are cheap and can establish whether the other two hypotheses warrant training. Measure each separately against the recorded current recipe. The recent calibrated ridge diagnostic shows that a large improvement in an auxiliary decoder need not improve final retrieval; every proposal therefore needs the deployed HOLD/TUNE endpoint, not just its local loss. These ideas are not a promise of 0.58 mean.
