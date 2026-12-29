# Why the historical and current HOLD truth differ

**Verified cause: the current rebuild applied additional cell QC before constructing the evaluation labels.** The held-out perturbation names and 5,000 response genes match, but the averaging populations differ. Both truth matrices were reconstructed from their respective hash-pinned atlases with **maximum absolute error 0.0**.

All numerical work ran through GitHub Actions on **mantra-rico-l4-regular-2**. The final successful audit is [run 36277634346](https://github.com/pvd232/rico-rebuild/actions/runs/36277634346), executed commit `54df5014bf48d525f7b681036f9fb681d4b4d888`. Its verified reconstruction stage came from run 36276785167, commit `f76a5513aca7fe5b0c156a5e7217cccc2b36cee4`. No model was trained or selected in this audit.

## What changed

The historical label builder uses the existing `qc_pass_minimal` flag. All 310,385 cells in its pinned atlas pass that flag. The current frozen atlas uses an additional QC mask:

| Population | Historical | Current | Excluded by current mask |
|---|---:|---:|---:|
| All atlas cells | 310,385 | 302,166 | 8,219 |
| HOLD treated cells | 46,194 | 44,659 | 1,535 |
| Global control cells | 10,691 | 10,576 | 115 |

The treated-cell count changes for **236 of 273 HOLD perturbations**. The other 37 perturbations still receive a different delta baseline because the global control pool changed.

For cell expression $x_{cg}$, perturbation cell set $P_p$, and control set $C$, the scoring target is

$$
y_{pg}=\frac{1}{|P_p|}\sum_{c\in P_p}x_{cg}
       -\frac{1}{|C|}\sum_{c\in C}x_{cg}.
$$

Here $x$ is per-cell log1p-CP10K expression. Changing either cell set changes the target even when retained cells have the same expression. The maximum treated-mean change is **0.563829064**; the maximum control-mean change is **0.008055449**. Their difference gives the previously observed maximum HOLD-truth difference **0.559812307**.

## Direct numerical proof

| Check | Result |
|---|---:|
| Rebuild historical HOLD truth from historical atlas | Max error **0.0** |
| Rebuild current HOLD truth from current atlas | Max error **0.0** |
| Rebuild archived historical control mean | Max error **0.0** |
| Historical expression, restricted to current cell selection, versus current HOLD truth | Max error **4.768371582e-7** |
| Shared-cell response expression, 1,510,830,000 entries | Max difference **4.768371582e-7**, RMS **2.278596657e-8** |
| Normalize original raw counts versus historical atlas, all 2,657,826,755 entries | Max difference **9.536743164e-7**, RMS **2.399511755e-8** |
| Replay frozen QC bounds, selected row indices and every selected barcode | **Exact match** |

These checks identify cell selection as the cause, to float32 roundoff. Both native truth matrices reproduce exactly. The tiny normalization differences cannot account for the observed 0.5598 target discrepancy.

## Which QC rules excluded the cells

The frozen producer keeps cells within median ± 5 median absolute deviations for each QC statistic. These three rules were active:

| Rule | Acceptance interval | All cells failing | HOLD cells failing | Controls failing |
|---|---|---:|---:|---:|
| log1p total RNA counts | [8.312208415, 10.664947557] | 3,625 | 597 | 61 |
| log1p detected genes | [7.554178300, 8.833727747] | 5,661 | 990 | 86 |
| Top 20 genes' count percentage | [9.941549059, 25.944028193] | 2,795 | 599 | 31 |

Failures overlap. Their union is exactly the **8,219 excluded cells**, including **1,535 HOLD cells and 115 controls**. Calling this a QC filter describes its implementation; this audit does not establish that every excluded cell was biologically undesirable.

The exact QC producer was recovered through the frozen Viper pointer chain: run `01M2QQ316ET91MR4AGDCZTET6K`, commit `f0b699fc44fc399c79d8c534dbdd9768988c8c4a`, completed 2026-09-17 13:21:55 UTC. Its legacy H5AD reader returned integer gene-name category codes. Consequently, it identified **zero mitochondrial genes**, while decoded metadata identifies **13**. Its mitochondrial QC terms were therefore inactive. The reader was fixed later in commit `25f0886c9b933db514d24671df63f1594c769dbd`, but the frozen dataset retained the earlier mask.

The audit executes the recovered producer's reader and QC functions and exactly matches the saved mask. Production code and the frozen baseline were not changed. In the raw audit JSON, `mitochondrial_genes_in_raw_axis` refers to the executed mask; `QC_metadata_decoding` records both the executed count of zero and the decoded count of 13.

## Frozen-prediction A/B decomposition

Every entry below is **HOLD Pearson Δ**. Predictions are identical across each column; only the evaluation target changes. The model's predicted control-shift output remains part of those fixed predictions. The mixed targets independently restore the treated-cell mean or the control mean. They are diagnostic combinations, not candidates for benchmark selection.

| Treated-cell pool | Control-cell pool | Frozen CURRENT predictions | Frozen historical Step03 predictions |
|---|---|---:|---:|
| Current | Current | **0.574751385** | **0.596684812** |
| Historical | Current | **0.584113958** | **0.608486435** |
| Current | Historical | **0.568934582** | **0.590308196** |
| Historical | Historical | **0.578698877** | **0.602549949** |

For historical predictions, restoring treated cells first contributes **+0.011801623010**. Restoring controls afterward contributes **−0.005936485857**, giving the observed net **+0.005865137153**. Control restoration alone contributes −0.006376615401; the score interaction is +0.000440129543.

For CURRENT predictions, the corresponding increments are **+0.009362572874** and **−0.005415080851**, for a net **+0.003947492022**. Control restoration alone contributes −0.005816803090; interaction is +0.000401722238.

Thus the quoted **21.1% of the nominal gap** is a conditional evaluation-population effect at fixed historical predictions. It is not an improvement in the model. This audit isolates evaluation-label construction; it does not estimate the additional effect of changing the FIT cell population during model training.

## Metric definitions and verification scope

Cell counts are counts of distinct cell barcodes assigned to the specified perturbations or control label. Max error is the largest absolute aligned array difference; RMS error is the square root of the mean squared difference. Exact mask replay compares every selected source row and barcode, not merely population counts.

Pearson Δ is the average rowwise Pearson correlation across the 273 perturbations and 5,000 response genes, using the same `pearson_delta` function as the frozen panel. The treated/control interaction is $s_{HH}-s_{HC}-s_{CH}+s_{CC}$, where the first subscript identifies the treated pool and the second the control pool. Conditional score increments subtract adjacent fixed-prediction evaluations.

No observations were used for a new model fit, no checkpoint or parameter was selected, and no model or truth file was overwritten. All eight scoring counterfactuals are reported. The original canonical checkpoint hash remains `3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1`.

## Evidence and replay

- [Machine-readable cause, scores and full provenance](../../../archive/reports/direct_mil_gap/truth_audit/direct-mil-truth-36277634346-1/cause/truth_cause_verified.json)
- [Exact truth reconstruction](../../../archive/reports/direct_mil_gap/truth_audit/direct-mil-truth-36277634346-1/reconstruction/truth_reconstruction.json)
- [Per-perturbation cell counts](../../../archive/reports/direct_mil_gap/truth_audit/direct-mil-truth-36277634346-1/reconstruction/cell_counts.json)
- [QC producer manifest and source references](../../../archive/reports/direct_mil_gap/truth_source_evidence/current_QC_producer_manifest.json)
- [Historical builder provenance](../../../archive/reports/direct_mil_gap/truth_source_evidence/manifest.json)
- [Verified ViperCloud receipt](../../../archive/reports/direct_mil_gap/truth_audit/direct-mil-truth-36277634346-1/cloud_results.ref.json)
- [Actions workflow](https://github.com/pvd232/rico-rebuild/blob/ae5d50654e1b5ca63369c7b0892a8f9dee72226f/.github/workflows/archive/direct-mil-gap-truth.yml)

ViperCloud revision **daa91e19024e9444104241ec6727e6db22143ed056fbbb2fc92bb6bd6b881e69** contains **29 verified files, 145,404,085 bytes**, including reconstructed means, all four counterfactual truth matrices, the complete frozen QC mask and every excluded barcode with its failure reasons. Its artifact prefix is `experiments/direct_mil_press_graph/36277634346/`.

| Input | SHA256 |
|---|---|
| Original raw counts | `3e5a63a9e892b21029bb55fca4e12517a49aad7af6c14133ca63d12cf68c6cee` |
| Historical normalized atlas | `51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060` |
| Current normalized atlas | `9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b` |
| Frozen current QC mask | `a8fbca96734afc41f7ede80106574024ed65b31ddca4107d5536703fcdd75b84` |
| Current scoring truth | `cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66` |
| Historical HOLD scoring truth | `30ab233c4563a27afbb8680ca44ead200db1066da1cb6a64c0f7496e8adf1585` |
| Frozen CURRENT prediction archive | `28b1a83dc5fc569948fcecdc561696a1135d17310b20d671cf4bd6df6c10b0e5` |
| Frozen historical prediction archive | `e39230c8c17954602a2c3dbfc26ed4759922be36bdabc6b27ffb96204a07f7fd` |

The immutable historical atlas is Hugging Face dataset `pvd232/k562-gwps-raw`, revision `c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee`, file `k562_gwps_essential_atlas_slim.h5ad`. The original raw-count source is Figshare file `35773219`. Both complete source files were SHA256-verified before reconstruction.

Execution history: run 36275974003 inspected the frozen inputs and atlas metadata. Run 36276254853 stopped on an audit-side symbol-alias check; the correct pre-verified atlas-index mapping was then used. Its dependent run 36276667909 stopped because the reconstruction was unavailable. Run 36276785167 completed both exact truth reconstructions, then rejected a QC replay using modern mitochondrial metadata. The successful final run 36277634346 reused that verified reconstruction and replayed the actual archived QC producer. No failed attempt produced a model-selection result.
