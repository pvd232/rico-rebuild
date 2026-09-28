# Optimized reconstruction and donor-withholding results

All experiments preserve the full 128D teacher response anchor, fading from 1 through teacher epoch 5 to 0.1 at epoch 15. Student alignment remains 1. Teacher/student/GNN/metric initialization is fresh; targets are actual observed FIT responses. Each checkpoint is a single predictor. No historical predictor imitation or ensembles. The original frozen pointer remains unchanged.

## Fixed endpoint screen

Three variants, two teacher seeds (123460/123461), and two student seeds (123460/123461). Teacher 15; student 32 primary and 16 secondary. HOLD has been used repeatedly for development. Means summarize scores across individual runs; predictions are never averaged.

| Variant | Mean HOLD | Worst HOLD | Best HOLD | Mean TUNE | Mean HOLD change |
|---|---:|---:|---:|---:|---:|
| baseline | 0.578696587 | 0.578265342 | 0.579190667 | 0.348985092 | +0.000000000 |
| varpro | 0.578707301 | 0.578094907 | 0.579131584 | 0.348903560 | +0.000010714 |
| episodic | 0.578800744 | 0.578407739 | 0.579228786 | 0.349061660 | +0.000104157 |

| Variant | Teacher seed | Student seed | HOLD | Paired HOLD change | TUNE |
|---|---:|---:|---:|---:|---:|
| baseline | 123460 | 123460 | 0.579008275 | +0.000000000 | 0.348598901 |
| baseline | 123460 | 123461 | 0.579190667 | +0.000000000 | 0.350021174 |
| baseline | 123461 | 123460 | 0.578265342 | +0.000000000 | 0.347583679 |
| baseline | 123461 | 123461 | 0.578322066 | +0.000000000 | 0.349736614 |
| varpro | 123460 | 123460 | 0.579114090 | +0.000105815 | 0.348558617 |
| varpro | 123460 | 123461 | 0.579131584 | -0.000059084 | 0.349899229 |
| varpro | 123461 | 123460 | 0.578488624 | +0.000223282 | 0.347472189 |
| varpro | 123461 | 123461 | 0.578094907 | -0.000227159 | 0.349684206 |
| episodic | 123460 | 123460 | 0.579076869 | +0.000068594 | 0.348689463 |
| episodic | 123460 | 123461 | 0.579228786 | +0.000038119 | 0.350070794 |
| episodic | 123461 | 123460 | 0.578489583 | +0.000224241 | 0.347688170 |
| episodic | 123461 | 123461 | 0.578407739 | +0.000085673 | 0.349798211 |

## What the decoder learned

VarPro solves an affine 128-to-210 decoder over all current FIT queries before every optimizer update. It minimizes standardized coefficient MSE plus ridge 1e-4 times squared decoder norm divided by 210. Its objective weight is 0.1. The solve uses float64 and an unpenalized intercept. At the optimum, the detached-decoder gradient equals the derivative through the solve; preflight verifies this. Reconstruction supplies a full-FIT gradient, while the original response and alignment objectives retain their 128-query minibatches.

| Variant | Epoch | Optimal FIT MSE | Readout-only fivefold MSE | Ridge penalty | Decoder norm |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 0.872178 | 1.079161 | 0.007465 | 125.203622 |
| baseline | 16 | 0.805896 | 1.027724 | 0.011490 | 155.323661 |
| baseline | 32 | 0.800113 | 1.022624 | 0.011090 | 152.597803 |
| varpro | 0 | 0.872178 | 1.079161 | 0.007465 | 125.203622 |
| varpro | 16 | 0.765744 | 1.028739 | 0.015731 | 181.740254 |
| varpro | 32 | 0.755043 | 1.022501 | 0.015932 | 182.897674 |
| episodic | 0 | 0.872178 | 1.079161 | 0.007465 | 125.203622 |
| episodic | 16 | 0.805673 | 1.028027 | 0.011539 | 155.660465 |
| episodic | 32 | 0.800226 | 1.022838 | 0.011119 | 152.796788 |

The fivefold diagnostic withholds targets from the readout fit only. The student embeddings and frozen upstream preprocessing were learned using all FIT; it is not an unbiased OOS test of the complete model. Readout files are stored separately and are never called during inference.

## Donor withholding and its scope

Each original minibatch remains the query set. Hide 20% of FIT donors, including all those queries. Mask their retrieval logits, remove their observed-node clamps, and recompute every two-hop KNN proxy using the exact top 16 remaining allowed donors. Newly unobserved graph positions receive proxy and GenePT inputs under the original GNN rules. Deployment restores the original full FIT memory and graph.

The pretrained FIT-derived descriptors and response projection remain fixed. This isolates donor/graph-seed regularization; it is not fully cross-fitted preprocessing. Poisoning hidden response seeds, donor values and teacher keys leaves graph inputs/predictions unchanged in preflight. The unmasked graph reconstruction matches the original graph within the specified tolerance.

## Per-epoch losses and gradients

Raw and weighted alignment/reconstruction losses, ridge penalty, retrieval coefficient/correlation losses, total objective, gradient clipping and fixed-probe shared-student gradient norms/cosines are logged each epoch. The episodic probe uses one fixed hidden set. VarPro probe gradients use its full-FIT fitted decoder on the fixed 128 FIT queries; actual training uses full-FIT reconstruction. For episodic runs, full_fit logs measure the complete deployment memory, while minibatch logs measure the masked training problem. These quantities should not be confused.

| Variant / epoch | Raw alignment | Raw reconstruction | Weighted reconstruction | Weighted alignment gradient | Weighted reconstruction gradient | Response gradient |
|---|---:|---:|---:|---:|---:|---:|
| varpro / 0 | 0.996651 | 0.872178 | 0.087218 | 0.621527 | 0.028532 | 0.055188 |
| varpro / 16 | 0.229982 | 0.765744 | 0.076574 | 0.223847 | 0.037707 | 0.022010 |
| varpro / 32 | 0.201438 | 0.755043 | 0.075504 | 0.227683 | 0.041548 | 0.025160 |
| episodic / 0 | 0.996651 | 0.000000 | 0.000000 | 0.621532 | 0.000000 | 0.054734 |
| episodic / 16 | 0.233946 | 0.000000 | 0.000000 | 0.227839 | 0.000000 | 0.023091 |
| episodic / 32 | 0.205054 | 0.000000 | 0.000000 | 0.231282 | 0.000000 | 0.025783 |

## Prespecified follow-up decision

A single change qualifies for third-teacher confirmation only with mean HOLD gain at least 0.0002, at least 3/4 paired wins, and worst HOLD no more than 0.0001 below baseline. The combination is tested only if both singles gain at least 0.0001 in mean HOLD.

```json
{
  "fixed_endpoint": 32,
  "variants": {
    "varpro": {
      "mean_HOLD_change": 1.0713717535693057e-05,
      "paired_HOLD_wins": 2,
      "worst_HOLD_change": -0.0001704341442140267,
      "qualifies_for_confirmation": false,
      "paired_differences": [
        {
          "teacher_seed": 123460,
          "student_seed": 123460,
          "hold_change": 0.00010581524776265283,
          "tune_change": -4.028462727340143e-05
        },
        {
          "teacher_seed": 123460,
          "student_seed": 123461,
          "hold_change": -5.908374308527531e-05,
          "tune_change": -0.0001219450240007025
        },
        {
          "teacher_seed": 123461,
          "student_seed": 123460,
          "hold_change": 0.00022328204725119427,
          "tune_change": -0.00011149020861545011
        },
        {
          "teacher_seed": 123461,
          "student_seed": 123461,
          "hold_change": -0.00022715868178579957,
          "tune_change": -5.240728414185325e-05
        }
      ]
    },
    "episodic": {
      "mean_HOLD_change": 0.00010415677408540103,
      "paired_HOLD_wins": 4,
      "worst_HOLD_change": 0.00014239755236389318,
      "qualifies_for_confirmation": false,
      "paired_differences": [
        {
          "teacher_seed": 123460,
          "student_seed": 123460,
          "hold_change": 6.859432222328099e-05,
          "tune_change": 9.05620820735864e-05
        },
        {
          "teacher_seed": 123460,
          "student_seed": 123461,
          "hold_change": 3.811859898505965e-05,
          "tune_change": 4.962045912065838e-05
        },
        {
          "teacher_seed": 123461,
          "student_seed": 123460,
          "hold_change": 0.00022424116034114316,
          "tune_change": 0.00010449127628003874
        },
        {
          "teacher_seed": 123461,
          "student_seed": 123461,
          "hold_change": 8.56730147921203e-05,
          "tune_change": 6.15976462446377e-05
        }
      ]
    }
  },
  "combine": false,
  "candidates": [],
  "rule_fixed_before_training": true,
  "HOLD_is_adaptive_development_data": true
}
```

Donor withholding is the only consistent positive signal: all four matched HOLD and TUNE scores improve, mean HOLD increases by 0.000104157, and worst HOLD improves by 0.000142398. The mean remains 0.001199256 below 0.58. At the secondary epoch-16 endpoint its mean HOLD gain is 0.000057164. This is a small exploratory benefit with two teacher seeds, not evidence of a 0.58 solution.

VarPro reduces optimal FIT readout MSE from 0.800113 for baseline embeddings to 0.755043 for its trained embeddings. Its own objective MSE decreases from 0.872178 at initialization to 0.765744 at epoch16 and 0.755043 at32. At32 the weighted reconstruction gradient norm is 0.04155, versus 0.02516 for response and 0.22768 for alignment. The previous SGD auxiliary head supplied only about 0.00274 at32. The optimized decoder therefore does impose a materially stronger representation-learning signal.

That stronger signal does not translate into consistent retrieval gains: VarPro wins two of four HOLD pairs, loses all four TUNE pairs, and reduces the worst HOLD by 0.000170434. Readout-only fivefold MSE stays about 1.0225 for both baseline and VarPro, above the standardized zero-prediction reference of 1.0. This supports a readout overfitting concern at this ridge strength; it does not prove that all reconstruction objectives or decoder regularization choices will fail. The decoder is no longer undertrained, but optimizing this objective is insufficient to solve the observed HOLD gap.

Neither single change meets the prespecified confirmation rule. VarPro also fails the minimum gain required to test the combination. No combination or third-teacher confirmation was launched. Keep the current full fading-anchor baseline as the reference; episodic withholding is retained as a small positive research result, without promoting the frozen pointer.

## Verification and receipts

### varpro_episodic_20260928

- Executed source: `c5e7da8ae46d79999bc7b459a49ed617b7f023dc`.
- [Successful run](https://github.com/pvd232/rico-rebuild/actions/runs/36403626930).
- Cloud revision: `f57017bdb38ea1ffaf603937c9b8f4e12ef35a2b9e5463a6dab34c95d20fb178`.
- Saved checkpoints: 60; fresh-process replay max error: 0.0.
- Individually verified cloud files: 313.
- [Exact checkpoint/key/readout receipts](varpro_episodic_20260928/receipt.json).
- [Loss figure](varpro_episodic_20260928/loss_trajectories.png), [student CSV](varpro_episodic_20260928/student_loss_trajectories.csv), [teacher CSV](varpro_episodic_20260928/teacher_loss_trajectories.csv).
