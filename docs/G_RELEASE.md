# G checkpoint release

`model_pipeline predict` reads [the production pointer](../models/direct_mil.json)
and [the input catalogue](../configs/inputs/mil_g.json). The release uses the
fixed `d2-r1000` G recipe at epoch 12, with seed 123467 as the default and
seeds 123468 and 123469 available through `--seed`. Epoch 12 led the scheduled
checkpoints for this recipe on adjusted TUNE in the
[pilot sweep](../experiments/gnn_neighborhood_verified/rtx/paired_scores.csv).
The [release selection](../experiments/mil_g_20261223/epoch12-selection.json)
records the fixed recipe and the three run and artifact identities.

## Run inference

Use the pinned RICO environment on CUDA. The exact replay was verified on
an NVIDIA RTX PRO 6000 Blackwell. The active Google Cloud identity needs read
access to the catalogue's private objects. `fetch` downloads the four shared
inputs and all three checkpoints. Add `--reference` for the smoke-test arrays.

VP estimates placement costs assuming a cold `model_pipeline fetch` from the
US multi-region bucket. The `[tool.vp.cost]` section in [pyproject.toml](../pyproject.toml)
selects records in the input catalogue across all replicas. Counting each
`remote_path` once gives seven objects (2.097 GiB). Cached inputs can reduce
the transfer. The estimate excludes optional reference arrays. Declaring the
inventory does not download anything. Run `fetch` explicitly to get the files.

```sh
python -m rico.commands.model_pipeline fetch --reference
python -m rico.commands.model_pipeline smoke --model mil
python -m rico.commands.model_pipeline predict --seed 123469 --split tune --output g_123469_tune.npz
python -m rico.commands.model_pipeline predict --split hold --output g_hold.npz
```

The loader verifies object sizes, SHA-256 digests, the checkpoint's input
manifest and the FIT reliability row order. It loads all state tensors strictly.
The learned projection supplies student features and graph donor similarities.
The fixed teacher keys stay in the checkpoint. Reliability rescales the donor
residual only. Output files contain `prediction`, `perts`, `genes`, `split`
and `checkpoint_sha256`. The smoke check requires exact equality of the ordered
perturbation IDs and adjusted prediction arrays for both splits of each seed.

## Verification and scope

The [native replay receipt](../experiments/mil_g_20261223/epoch12-replay.json)
records exact prediction agreement for all six seed/split pairs. This verifies
checkpoint loading and inference in a separate process from training. The
[original replication driver](../experiments/gnn_neighborhood_verified/replicate_g.py)
records training and grades frozen predictions. `run --train` reproduces the
separate paper workflow; the October VIPER training benchmark belongs to STRING112.

The [release scores](../experiments/mil_g_20261223/epoch12-results.json) use
reliability-adjusted predictions. Scoring averages per-perturbation Pearson
correlations in float64 over 5,000 genes, with 82 TUNE and 272 HOLD
perturbations. HOLD has informed research; the scores are descriptive. The
[full sweep results](../experiments/gnn_neighborhood_verified/rtx/fresh_scores.csv)
retain the exploratory higher-rate recipes separately.

## Rollback

Use a separate worktree at `rico-pre-g-20261223-main` and the
[October model record](../models/archive/direct_mil_string112_20261007.json).
Verify access to its original private bucket and the checkpoint digest before
switching serving traffic. The pre-migration tags and private recovery bundle
preserve the code and identities independently of cloud access.
