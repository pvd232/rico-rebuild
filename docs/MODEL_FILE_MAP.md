# RICO release model file map

This map follows the two current K562 model pointers: **G MIL, epoch 12** and
**asymmetric Hopfield**. A fresh training replay starts from new weights
with the release's prepared inputs. The preparation files below explain
where those inputs come from.

## Run records

| Run | Start here | Checkpoints, predictions, and traces |
|---|---|---|
| G MIL release, epoch 12 | [Selection and VIPER IDs](../experiments/mil_g_20261223/epoch12-selection.json) · [All three seeds' scores](../experiments/mil_g_20261223/epoch12-results.json) | [Release object paths and digests](../configs/inputs/mil_g.json) |
| G MIL fresh replay, seed `123467` | [Replay receipt](../experiments/mil_g_20261223/model-file-map-replay.json) | Mac: `~/Library/Application Support/RICO/model-file-map-1223/`, files `g-packet.tar` and `g-trace.tgz` |
| Same-GEM mean vs. unrestricted OT, epoch 16 | [Full-precision scores, VIPER IDs, and prediction digests](../experiments/mil_g_20261223/same-gem-epoch16-scores.json) · [Protocol and results](https://github.com/pvd232/rico-rebuild/blob/68f7c1803d1f2dd3a08838b0828865681b33831a/experiments/rico_information/external/README.md#same-gem-control-refit) | Mac: `~/Library/Application Support/RICO/info-1223/gem/`, files `same-gem-{us,eu}.json` and `same-gem-{us,eu}-scores.json`. VIPER manifests: `~/Developer/rico-publish-plans/experiments/same_gem_cuda_*`. |
| Asymmetric Hopfield release | [Certification and archive index](HOPFIELD_CERTIFICATION.md) · [December 20 replay scores](../experiments/paper_replay_20261220/results.json) | [Model pointer and artifact references](../models/asymmetric_hopfield.json) |
| Asymmetric Hopfield fresh fit, seed `123457` | [Fit receipt](../experiments/hopfield_training_20261007/model-file-map-fresh-20261223.json) | Mac: `~/Library/Application Support/RICO/hopfield-fresh-1223/hopfield-result.tar.gz` |
| Earlier G recipe sweeps | [Paired TUNE scores](../experiments/gnn_neighborhood_verified/rtx/paired_scores.csv) · [Fresh-seed scores](../experiments/gnn_neighborhood_verified/rtx/fresh_scores.csv) · [Held-checkpoint scores](../experiments/gnn_neighborhood_verified/rtx/held_scores.csv) | The score tables identify the runs; see the [sweep results guide](../experiments/gnn_neighborhood_verified/rtx/RESULTS.md). |
| MIL original vs. repeated-mean bags, Hopfield breadth, CPU pilot, and transfer | [Study results and verified exports](https://github.com/pvd232/rico-rebuild/blob/68f7c1803d1f2dd3a08838b0828865681b33831a/experiments/rico_information/external/README.md) | The study page links the VIPER exports and the input and prediction hashes. |

## Shared response construction

| Step | File | What it produces |
|---|---|---|
| Match controls | [`response_populations.py`](../src/rico/domain/response_populations.py), `_match_controls` | Unbalanced Sinkhorn weights from distances between whitened control-program coefficients. Each treated row is normalized across controls. |
| Subtract matched expression | [`response_populations.py`](../src/rico/domain/response_populations.py), `build_response_populations` | Each FIT treated cell's expression minus its own weighted control expression profile. Averaging the weights within a perturbation gives the control reference for the perturbation mean. |
| Assemble model inputs | [Model input inventory](MODEL_INPUT_INVENTORY.md) and [VIPER pipeline map](VIPER_MODEL_PIPELINES.md) | The shared response and gene axes, model-specific FIT and TUNE inputs, and separate HOLD scoring truth. |

## G MIL · `d2-r1000`, epoch 12

The cell-bag teacher learns from FIT cell residuals. The student learns a
gene-identity query for retrieving FIT responses; the release also weights
the donor residual by reliability.

| Step | Code or record | Files read or written |
|---|---|---|
| Lock recipe and seed | [Epoch-12 selection](../experiments/mil_g_20261223/epoch12-selection.json) | The pilot TUNE sweep fixes epoch 12. The release uses seed `123467` by default. |
| Stage the training workspace | [`phase1.py`](../experiments/gnn_neighborhood_verified/rtx/phase1.py) and [`phase1_prepare.sh`](../experiments/gnn_neighborhood_verified/phase1_prepare.sh) | The staged archive restores the pinned environment, prepared response inputs, priors and correction artifacts, then writes `inputs.checked`. |
| Fit teacher and student | [`peak_replay.sh`](../experiments/gnn_neighborhood_verified/peak_replay.sh), [`train_g.py`](../experiments/gnn_neighborhood_verified/rtx/train_g.py) and [`render.py`](../experiments/gnn_neighborhood_verified/rtx/render.py) | The replay command is `bash peak_replay.sh d2-r1000 replicate 123467` inside the staged workspace. An empty seed cache gives a fresh teacher. The run writes `model-12.pt`, `epoch12.npz`, `training.json`, `epochs.jsonl`, `steps.jsonl` and `spec.json`. |
| Score the fixed checkpoint | [`replicate_g.py`](../experiments/gnn_neighborhood_verified/replicate_g.py) and [`held_scores.py`](../experiments/gnn_neighborhood_verified/held_scores.py) | The replay writes `predictions.npz` and `receipt.sha`. Scoring compares the fixed TUNE and HOLD predictions with the corresponding truth, with Pearson correlations averaged across perturbations. |
| Serve the model | [Model pointer](../models/direct_mil.json), [input catalogue](../configs/inputs/mil_g.json), [`registered_mil.py`](../src/rico/commands/registered_mil.py) and [`g_checkpoint.py`](../src/rico/domain/mil/g_checkpoint.py) | `model_pipeline predict` loads the selected `model.pt`, `manifest.json`, `response_data.pt`, `priors.npz` and `noise.npz`. [Release smoke checks](G_RELEASE.md) also load reference `predictions.npz`. |

The production replay uses the G experiment driver.
`model_pipeline run --train` trains the historical paper recipe.

In the staged training workspace, `corrected/work/` supplies `priors.npz`
and `M/tune_truth.npz`. Its `sensitivity/independent/` directory holds the
prepared response tensors (`response_data.pt`), sampled cell residuals
(`cell_pool.pt`), auxiliary model inputs (`dependency.pt`) and `manifest.json`.
The replay also reads `routing.npz` and `noise.npz` from its staged `arm/`.

## Asymmetric Hopfield · seed `123457`

The encoder learns to retrieve perturbation-level FIT responses. The fresh
encoder fit uses prepared donor keys and a fixed teacher similarity target.

| Step | Code or record | Files read or written |
|---|---|---|
| Prepare input roles | [Frozen download bundle](../configs/inputs/hopfield_frozen_bundle.json) and [resolved input references](../experiments/hopfield_certification_20261007_inputs/runs/frozen/01M4BH34VA83GDRGGCXCM98N7J/model_inputs.json) | The bundle pins eight files by byte count and digest. The six training files and two scoring files enter different stages. |
| Fit and select encoder | [`publish_hopfield_benchmark.py`](../src/rico/commands/publish_hopfield_benchmark.py), [`asymmetric_hopfield.py` plan](../src/rico/plans/asymmetric_hopfield.py), [`training.py` stage](../src/rico/stages/hopfield/training.py) and [`fit_encoder`](../src/rico/domain/hopfield/asymmetric/training.py) | Reads `fit_data.pt` (FIT responses), `queries.pt` (query features), `validation.pt` (TUNE truth), `keys.pt` (FIT donor keys), `teacher.pt` (FIT similarity target) and `calibration.json` (loss weights and input digests). Writes `model.pt`, `resume.pt`, `tune_predictions.npz` and `selection.json`. |
| Score the fixed checkpoint | [`inference.py`](../src/rico/stages/hopfield/inference.py) and [`retrieval.py`](../src/rico/domain/hopfield/asymmetric/retrieval.py) | The encoder prepares donor `memory.pt` and encoded `queries.pt`. Evaluation reads `benchmark_split.npz` and `benchmark_truth.npz`, then writes `predictions.npz`. |
| Find the release | [Model pointer](../models/asymmetric_hopfield.json) and [certification](HOPFIELD_CERTIFICATION.md) | The pointer identifies the checkpoint, TUNE-selected retrieval policy and confirmed benchmark for each seed. |

The [December 20 prepared-input replay](../experiments/paper_replay_20261220/README.md#repeating-the-comparison)
gives the exact `--prepared --candidate-only` command for reproducing the
release checkpoint. For a fresh fit from available data, the
[development training script](../tools/check_prepared_models.py) accepts
prepared FIT tensors and split targets. Both paths call the same encoder
trainer.

## Training verification

| Model | Seed | TUNE Pearson delta | HOLD Pearson delta | Evidence |
|---|---:|---:|---:|---|
| G MIL | 123467 | 0.6726125513 | 0.6347575581 | [Fresh Blackwell replay and file-open trace](../experiments/mil_g_20261223/model-file-map-replay.json). The teacher and predictor started fresh, and the epoch-12 checkpoint and prediction archive matched the release byte for byte. |
| Asymmetric Hopfield · rebuilt inputs | 123457 | 0.6535324385 | 0.6063599120 | [Fresh Blackwell fit and file-open trace](../experiments/hopfield_training_20261007/model-file-map-fresh-20261223.json). The encoder completed 180 epochs; TUNE selected epoch 30. |
| Asymmetric Hopfield | 123457 | 0.6510025397 | 0.6029312756 | [December 20 L4 replay `01MAAZ7KS6K0HFP23V48QAG6J7`](../experiments/paper_replay_20261220/results.json) reproduced the selected checkpoint and both prediction digests. |

The fresh Hopfield fit took cached K562 matched-response means and annotation
memberships, rebuilt the response dictionary and Family64, and refit keys,
teacher similarities, and loss calibration. The [training helper](../tools/run_txpert_split.py)
fit the encoder and scored the TUNE-selected checkpoint on HOLD. This run
verifies the training path with rebuilt inputs; the December 20 result verifies
exact reproduction of the release.
