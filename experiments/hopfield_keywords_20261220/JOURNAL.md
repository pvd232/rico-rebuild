# Hopfield ablation of the UniProt keyword filter · December 20, 2026

Restoring nine common keywords let the model distinguish every HOLD input. Pearson Δ was slightly lower for all three seeds on both TUNE and HOLD. The paired 95% interval for the mean HOLD change includes zero. The [paper baseline](../hopfield_sweep_20261220/JOURNAL.md) uses all 6,766 columns. The 6,757-column model remains the historical comparator for this experiment.

| Annotation columns | Distinct Family64 vectors | Distinct HOLD vectors | Mean TUNE | Mean HOLD |
|---|---:|---:|---:|---:|
| 6,757 | 2,023 / 2,057 | 271 / 272 | 0.650686 | 0.604834 |
| 6,766 | 2,041 / 2,057 | 272 / 272 | 0.650270 | 0.604174 |

The expanded model changed mean HOLD Pearson Δ by -0.000660 (paired 95% interval [-0.001382, +0.000097]). The largest decrease was on seed 123459.

| Seed | Epoch | Donors | Temperature rule | TUNE | HOLD | HOLD change | VIPER run ID |
|---:|---:|---:|---|---:|---:|---:|---|
| 123457 | 40 | 400 | `fixed_070` | 0.6505977 | 0.6028273 | -0.0001040 | `01MAB5GMDS6VVA52DZP7KH08YR` |
| 123458 | 40 | 800 | `fixed_070` | 0.6480693 | 0.6036197 | -0.0001515 | `01MAB5GNX5Z38NVSSG93TGM7YC` |
| 123459 | 50 | 600 | `fixed_070` | 0.6521416 | 0.6060753 | -0.0017233 | `01MAB5GPD9ZQ43TSN91J9P6HQ9` |

## Did the new features separate POP4 and RPP14?

The only retained annotation separating POP4 from RPP14 in the original design was GO:0030677, which had no positive FIT examples. Its ridge coefficient was zero. Restoring Phosphoprotein added a difference with FIT support. The Family64 distance between these two HOLD rows increased from zero to 0.06472. Their predictions differed in every expanded run, yet their mean within-seed correlation was 0.99999874. Distinct descriptors alone produced little separation in the predicted responses for this pair.

## Design

We asked whether restoring nine common UniProt keywords improved predictions on unseen perturbations. The reference is the [three-seed L4 replay](../paper_replay_20261220/README.md). We changed the annotations used to construct Hopfield queries. We kept all measured donor responses, donor keys, teacher targets, control shifts and split assignments fixed.

The [original filter](../../src/rico/priors/modern_annotations.py) excludes keywords found in more than 30% of the 2,057 perturbations. We appended 3D-structure, Acetylation, Alternative splicing, Cytoplasm, Nucleus, Phosphoprotein, Proteomics identification, Reference proteome and Ubl conjugation. For each gene we took the union over the accessions in the frozen UniProt request manifest. All other membership columns retained their original order.

The [VIPER preparation stage](../../src/rico/stages/hopfield/keywords.py) aligned HGNC identities to the original split and used the shared FIT response frame from the frozen MIL dependency. The [ridge solver](../../src/rico/priors/supervised_family.py) fit the map into 64 coordinates on 1,703 FIT rows with penalty 100,000 and the same normalization rule. Before adding columns, the stage required exact equality with all 2,057 frozen Family64 vectors. We then repeated the fit using 6,766 columns. The [driver](../../src/rico/commands/prepare_hopfield_keywords.py) replaced only the FIT and query artifacts in the prepared manifest.

We trained the shared encoder from fresh weights for 180 AdamW updates per seed on one NVIDIA L4. We retained the original loss weights (KL 1, matched MSE 443.4873806627321) to hold the objective fixed. We did not recalibrate the gradient ratio on the expanded design. TUNE selected the epoch, donor count and temperature policy for each seed. The comparison includes the resulting changes in retrieval policy.

The paired interval resamples 272 HOLD perturbations with replacement after averaging each perturbation's three matched seed differences. We used 10,000 NumPy draws with seed 123457 and percentile endpoints at 2.5% and 97.5%. This describes variation across perturbations conditional on these seeds.

## Reproduction and checks

The [archive index](archives.json) gives private object generations and checksums. Restore the Hopfield parent and replay in their original workspace and the MIL parent in its original workspace. The keyword archive adds the new VIPER records, source ZIP, saved predictions, weights, and runtime records to the Hopfield workspace. The MIL dependency stays in its original store. The shell commands in `keywords/run.sh` record the VM layout. To repeat elsewhere, provide the same ZIP at an authenticated GCS URL and use fresh experiment IDs. The refit command checks the ZIP digest. It contains the annotation matrix, catalog, accession assignments, 33 UniProt responses, annotation metadata and partition order.

The [result file](results.json) links the preparation run, per-seed checkpoints and predictions to the VIPER run IDs. Each run recorded 181 objective values, 19 TUNE measurements and one HOLD score. VIPER's exact HOLD comparator passed. A separate CPU float64 rescore agreed to within 1e-12. We used candidate runs and skipped a second independent full training replay. The post hoc pair analysis and bootstrap use the saved arrays and the archived `keywords/score.py` script.

Ruff check, Ruff format check and Pyrefly each passed on 291 active files with zero findings or errors (exit 0). The 36 targeted objective tests passed (exit 0). The separate scans of 49 archived files reproduced the earlier failures of 629 Ruff findings, 37 files needing formatting and 527 Pyrefly errors (exit 1 each). The archive retains the reports and file lists.
