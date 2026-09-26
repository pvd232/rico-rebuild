# Response-cell input ablation — September 26, 2026

Both full-input arms completed on the authorized NVIDIA L4 at mantra-rico-l4.
The original 64D reference reproduced exactly: TUNE 0.34798872555138527 and HOLD 0.574751385138619.
Neither wider input improved HOLD in this one-seed screen. TUNE selected the 5K arm by +0.000120353; it remained a diagnostic candidate and was not promoted.

## Results

| Teacher cell input | Cell encoder | Teacher FIT LOO coefficient correlation | Teacher selected epoch | Student TUNE Pearson Δ | Student HOLD Pearson Δ | HOLD change vs 64D |
|---|---|---:|---:|---:|---:|---:|
| SVD64 reference | 64 → 256 → 128 | 0.738917 | 25 | 0.347989 | 0.574751 | 0 |
| Full 210 coefficients | 210 → 256 → 128 | 0.737609 | 35 | 0.345745 | 0.573403 | -0.001348 |
| Full 5,000-gene residual | 5000 → 256 → 128 | 0.762649 | 40 | 0.348109 | 0.573015 | -0.001736 |

The two new teachers trained in 9.47 and 21.69 seconds respectively. The 5K arm peaked at 6.34 GB of PyTorch allocated GPU memory. Its selected teacher checkpoint was at the 40-epoch budget boundary; this experiment does not establish convergence.

Paired bootstrap 95% intervals for HOLD differences were [-0.005372, +0.002634] for 210D and [-0.005433, +0.001836] for 5K. These cover perturbation resampling at one fixed seed, not teacher/student seed variation or selection uncertainty.

## What changed

The response-cell input and the first learned layer's input width changed. Everything afterward remained 256 hidden → 128 latent → additive Family64 identity conditioning → four-head self-attention → MIL attention pooling. The full210 coefficients were constructed before SVD compression using the same frozen gene-to-coefficient encoder and ridge 0.001. The 5K input was the complete matched-control gene residual, not raw expression counts.

All representations used exactly the same 169,637 selected FIT cells, with up to 192 cells per perturbation and the same padding masks. Column scaling used FIT perturbation-level aggregates in the respective input space. Thus this is a comparison of the full standardized representations; it does not isolate truncation separately from coordinate basis/scaling.

Common teacher parameters were initialized identically to the original 64D teacher. The changed input matrix was initialized separately using a fixed seed and width-appropriate fan-in. Parameter counts were 269,778 (64D), 307,154 (210D), and 1,533,394 (5K), so parameter count was not held fixed.

Teacher objectives, original FIT leave-one-out checkpoint selection, 40-epoch budget, optimizer and batch seed were unchanged. Every student used the original 176D input, canonical seed 123460, fixed 16 epochs, original aligned coefficient/correlation/identity loss and T=.20 plus Family64 cosine weight 4. Donor coefficients, decoder, control shift and scoring truth stayed frozen. No TUNE/HOLD response cells entered the teachers.

The cached 64D teacher was reused after exact input-hash and key-replay verification. Its canonical student was retrained and reproduced both baseline metrics exactly. All three arms were ranked by TUNE and the ranking was saved before opening HOLD labels.

## Interpretation

The user's proposal is structurally valid: a learned 128D cell representation can be trained from all 210 coefficients or all 5K residual genes. The earlier 64D compression is not required by the attention layer's dimensions.

SVD64 retains 91.90% of uncentered FIT perturbation-level coefficient energy, but only 79.00% of the selected individual cells' coefficient energy. The omitted cell variation is real information loss, although this diagnostic does not determine how much is useful signal.

The 5K teacher improved FIT retrieval correlation from 0.7389 to 0.7626, but its student did not improve HOLD. This is consistent with a transfer limitation between privileged response-cell representations and descriptor-only queries; it does not prove that mechanism. The screen provides no evidence to replace the frozen candidate on the strength of wider cell inputs alone, and it does not rule out gains with other optimization or seeds.

## Verification and reproducibility

Executed source commit: fa49429 (full SHA in input_manifest.json).
Base source commit: 95187fabb09db342ab848f5c9c77c2a9c8eb4f2a.
Branch: experiment/direct-mil-cell210-20260926.
Execution: direct SSH on the user-authorized L4, not local training and not a GitHub Actions run.

All saved teacher keys and student predictions were reloaded and reproduced with maximum absolute error 0. Frozen baseline metric error was 0. Reprojecting full210 cell coefficients into the frozen64 inputs differed by at most 0.0000228882, consistent with floating-point operation ordering.

ViperCloud revision: c693cebc94e3bba17b64a5ab4d61f913c78f1340e8596c7808f500b719902d43.
Snapshot contains 43 verified files totaling 93,537,646 bytes, including teacher/student checkpoints, predictions, transforms, sampled cell rows, exact code, hashes and logs of training metrics.

Artifact prefix: experiments/direct_mil_cell_input_ablation/20260926-r1/.
L4 output: /home/machina/rico-controlstate-stopping-experiment/cell_input_ablation/20260926-r1.

The compact JSON results and cloud receipt are checked in alongside this report.
