# Complete GRN-source block removal from asymmetric identity

## Completed result

GitHub Actions run **36111940969**, job **107997159938**, completed successfully at commit **3e069b685c5740b4ae057e5129c708e05d28e0f9** on the self-hosted L4. Both configurations were trained with all three paired seeds, selected on TUNE, evaluated on HOLD, independently replayed, and published to Viper Cloud. The no-GRN candidate was not promoted; all accepted artifacts remain unchanged.

**Removing the block lowers canonical HOLD Pearson-Delta from 0.5707383155822754 to 0.5687229037284851.** The three-seed mean falls from **0.5706992745399475 to 0.5687291423479716**. The loss occurs in every seed. TUNE also prefers the original configuration.

| Identity configuration | Canonical TUNE PD | Mean TUNE PD | Canonical HOLD PD | Mean HOLD PD |
|---|---:|---:|---:|---:|
| Original four-prior identity | 0.334134370 | 0.333681464 | 0.570738316 | 0.570699275 |
| Entire GRN-source block removed | 0.332854152 | 0.332365274 | 0.568722904 | 0.568729142 |

Canonical is seed 123457. Means are averages of separately scored models, not ensembles.

| Seed | Original HOLD PD | No-GRN HOLD PD | Difference |
|---|---:|---:|---:|
| 123457 | 0.570738316 | 0.568722904 | -0.002015412 |
| 123458 | 0.571705103 | 0.569231808 | -0.002473295 |
| 123459 | 0.569654405 | 0.568232715 | -0.001421690 |

The mean paired score-vector difference is **-0.0019701466**, with a conditional 95% paired-perturbation bootstrap interval **[-0.0034111534, -0.0005985332]** (10,000 draws, resampling the same perturbations jointly across fixed models). This is conditional on the fitted models and not adjusted for repeated developmental use of HOLD. Tiny differences from subtracting aggregate means arise from float32 reduction arithmetic.

Both arms select epochs **60, 40, 40**. The canonical no-GRN arm selects top-k 1600 instead of the original 1200; the other seeds retain their original selected inference settings. Mean TUNE decreases by **0.0013161898**. No HOLD-driven retuning occurred.

## Meaning of the result

This falsifies the narrow expectation that the existing GRN-source block can be discarded without measurable cost under the matched recipe. It contributes a modest incremental benefit to the existing identity representation.

It does **not** establish that this benefit is regulatory propagation. The preceding completed run **36109862564** showed mean HOLD **0.570563912** with restart-only, close to **0.570699275** for the original block, whereas repaired PPI+Joung diffusion gave **0.570507288**. Taken together, the results support retaining the useful functional restart-derived feature while keeping its meaning separate from a functioning GRN. A new regulatory representation still needs an isolated demonstration of additional value. The earlier scores are from that separately verified run, not additional models trained here.

The scope is specifically GRN-source removal from the **perturbation-identity regression**. The control predictor, response geometry and gene-shift predictor remain frozen; this is not a claim of eliminating every possible historical GRN dependency in the entire pipeline.

## What was actually removed

All **256 GRN-source columns** were physically omitted before FIT-only grouped-ridge fitting, reducing raw input width **9322 to 9066**. The retained blocks are, in order:

- Gene-family: 8810 columns.
- PPI spectral: 128 columns.
- CORUM: 128 columns.

No restart, diffusion, imputation or zero-effect surrogate replaces the deleted block in the trained candidate. The grouped ridge is refitted from these three blocks and the Hopfield adapter is retrained from the same paired initializations as the original arm. Remaining per-column penalties stay at 100000, 12500 and 100000 respectively; no redistribution or rescaling of penalties occurs after deletion. Retained input normalization is unchanged.

The response-SVD64 ridge targets are reused, not recomputed. Family64 stays 64-dimensional; the shared Hopfield encoder stays 192->384->128, with Q=[0,0,Family64] and K=[0,observed FIT Response64,Family64]. The 1427/357/273 split axes, full FIT donor bank, original donor-KL loss, 90 updates, optimizer settings, control predictions and deployment-routed predicted gene shift are unchanged. There is no cross-fitting or new biological source in this experiment.

## Checks and provenance

All three original adapter checkpoint tensors and selected policies reproduce exactly, and the canonical original HOLD score reproduces exactly. The separate original four-prior ridge reconstruction is exactly equal on FIT and differs on TUNE/HOLD by RMSE approximately 5.39e-7/6.30e-7, within the established numerical tolerance.

An untrained algebraic check confirms that physically omitting the columns agrees with zeroing that block before the full-width ridge solve, within float32 arithmetic tolerance. This check is not an extra trained model. The final all-gene Family64 changes by relative Frobenius norm **0.042529825**, and the HOLD identity rows by **0.060125687**, relative to the historical identity.

In a fresh process, the no-GRN ridge outputs and normalizers rebuild **exactly**, and all **six HOLD prediction matrices replay exactly**. NumPy float64 correlations independently verify the reported score vectors. All predictions were saved before opening HOLD truth. A downloaded-archive check also verified the archive digest, 11 prepared-file hashes, six checkpoint hashes, six prediction hashes, all prediction shapes (273x5000), score-vector means, and the verified summary digest.

Actions artifact **10853816468**, `grn-block-removal-36111940969`:

- Archive SHA-256: `06fcf25a9eb5911b06b415fab117d12a30d9871fee7238c4b7d88b183b701825`.
- Verified summary SHA-256: `5967ca50957d9b58e9bd365a19c9850d6784b0fd1d8644f003b92f41d4bc7c19`.

Viper Cloud owner **pvd232**, workspace **rico_rebuild**, bucket **mantra-mlfg-prod-uscentral1-8e7a**, prefix **viper**. Snapshot revision:

`695beaeb5920c4f189ce5162d7b6b75b7297bd7d8db6a2dbb3036278e754da26`

Publication manifest: `experiments/grn_recovery/drop_grn/36111940969/publication_manifest.json`, SHA-256 `2f0aa11cd3e8fca734b675ca8a8a580bf1d5a13994c55bcae87d332ef254e0b7`. All **49 published cloud files** were verified. The snapshot includes the YAML plan, resolved receipt, parent native-source references, identity matrices, normalizers, checkpoints, selections, predictions, scores and verification receipts. Execution is explicitly recorded as standalone Actions, `native_viper_stage_execution=false`.
