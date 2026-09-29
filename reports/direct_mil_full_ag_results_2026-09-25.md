# Full AlphaGenome initializer: controlled result

Run **36182255582**, source **895e8247ec6471c0f2b4bc5670bd19703e26c4bc**, dedicated **mantra-rico-l4-regular-2**. Three new fits, all checkpoint verification and durable publication completed successfully. **Reject this AG variant; no promotion.**

| Initializer under frozen alignment | Selected epoch | Mean TUNE | Mean HOLD | HOLD seed SD |
|---|---:|---:|---:|---:|
| Raw biological priors | 8 | 0.330658439 | 0.551896413 | 0.00741988 |
| Full AlphaGenome vectors | 16 | 0.271789749 | 0.458864568 | 0.00294120 |

AG loses **0.058868690 TUNE**, with zero of three paired seed wins. HOLD paired loss is **0.093031845**, with descriptive crossed seed/perturbation 95% interval **[−0.110695952, −0.075700015]**. The epoch and rejection were fixed on TUNE before HOLD truth was opened. Repeatedly observed HOLD is a development set, not an untouched final test.

## What was held fixed

The TUNE-selected frozen-alignment mechanism was retained: sparse Gumbel selection, the same straight-through derivative, non-DEG and alignment coefficients, original seeded fixed target map, graph relations, GenePT semantic queries, predicted Control64, fixed teacher keys/response memory/decoder/correction, optimizer, three seeds and 8/16/32 checkpoint schedule.

AG uses all **138752 coordinates**: RNA81920, TF39168, histone1280, ATAC16384. Inputs already contain log1p tracks; no second log, PCA, position averaging or coordinate dropping was applied. Each block uses its FIT coordinate mean and one shared FIT block RMS. All genes are covered and all input values are finite. Each modality still projects to 32 dimensions, followed by the same 128D fusion/GNN. Every shared state tensor and the downstream RNG state exactly match the raw-reference initialization; only feature adapters change. Parameter count consequently rises from **1965248** to **6107008**. This intrinsic capacity change is part of the full-vector input comparison.

## Failure statistics

The complete learning curve makes the distinction between optimization and transfer clearer than the first checkpoint alone:

| AG epoch | Mean FIT leave-one-out coefficient correlation | Mean TUNE gene Pearson Delta |
|---|---:|---:|
| 8 | 0.636226 | 0.269680 |
| 16 | 0.697163 | 0.271790 |
| 32 | 0.722542 | 0.270407 |

The raw-prior selected checkpoint has FIT coefficient correlation **0.715250**. These FIT and TUNE columns are different metrics and should not be subtracted from each other. Within each column, however, the trend is clear: AG learns the FIT responses much better with additional training while TUNE remains near 0.27. The early FIT gap closes relative to the selected raw reference without recovering held-out performance. Additional epochs in this schedule therefore do not solve the transfer gap.

At the selected AG epoch16, teacher-identity loss is **0.1808–0.1834**, coefficient MSE **0.01738–0.01812**, and selector gradient norm **0.00454–0.00686**. There are no fallback selections or disconnected-selector indications. Frozen-map alignment remains **1.574–1.596**, unlike the low loss obtained by allowing the target map to collapse. Preserving target geometry does not by itself make the context predictive.

This establishes a failure of the **full-track MLP initializer within this fixed-decoder heterogeneous MIL adaptation and training recipe**. It does not establish that AlphaGenome representations generally lack perturbation information, or distinguish feature mismatch from adapter inductive bias and regularization. It also does not invalidate the canonical papers' full jointly learned prediction systems. Final context-use lesions are reported separately rather than inferred from high cosine alone.

## Runtime and verification

- Twelve saved checkpoints—nine new AG checkpoints and three reused selected raw controls—replayed every prediction field with **zero maximum error**.
- Three complete 32-epoch fit loops took **277.38 seconds**. First-backward allocated memory peaked at **2.962 GiB**. All features and training tensors remained on the L4; no cell-level ingestion occurred.
- Manifest SHA256: `c2490c01212e5c9fc70db971942b044a0b6d4e851e0b175e7ea82b89737a4a2b`.
- Viper snapshot: `5199ed08df35358ac97b0c72924d2631e5249f740ece179aaf9d56d656d24d63`; **84 files, 429263484 bytes**, all cloud files verified.

The existing Control64 reference remains ahead at **0.574710 HOLD**. This trial does not meet the **0.62** target or justify replacing the current model.
