# Paper reproduction status

Execution is available through the connected terminal and GitHub Actions. The SSH/IAP reauthentication failure is separate; it does not prevent Actions jobs on the online L4 runner. No read-only restriction applies to this working repository.

## Completed

Bootstrap Actions run `36226437214`: succeeded. Isolated Python 3.12.13 / PyTorch 2.6.0+cu124 environment; original public TxPert source pinned at `08d82eea86746b044cf7531f4ec8c5f60e1cb73f`; public author checkpoints and K562 cache downloaded and checksummed.

Native checkpoint evaluation Actions run `36226731989`: succeeded on `mantra-rico-l4-regular-2`. Released `K562_unseen_pert_gat.ckpt` was loaded strictly and scored using the author evaluator. Native batch-matched gene Pearson Delta is `0.5954940319061279`; global-control variant is `0.5965229868888855`. Evaluation covers 272 test perturbations, 38,475 test cells and 5,000 expression genes. This is checkpoint inference, not a training reproduction.

The native source splits contain 734 training and 82 validation perturbations. Normalization, controls and splits differ from RICO. These scores do not establish the requested `0.620` RICO result, and no incumbent was replaced. Exact configuration, per-perturbation metrics and axes are in `native_reference/`.

## Outstanding work

AdaPert full-predictor reconstruction and training; original TxPert full-predictor retraining; then the heterogeneous sparse fusion. No completed training score for those stages is claimed. The existing `PROTOCOL.md` governs the campaign. AdaPert source equations and supplementary implementation descriptions must be reconciled explicitly rather than claiming an exact author-code reproduction when no author implementation has been located.

## 2026-09-26 08:05 UTC — AdaPert-first campaign is executing

Actions `36228538641`, training source `78b333e`, runs the full AdaPert reconstruction first, then from-scratch released-architecture TxPert, then heterogeneous fusion. CPU and CUDA selector checks passed. Native data contain 111,770 training cells including controls, 10,918 validation cells and 38,475 test cells; the reconstructed measured-gene STRING graph has 4,509 nodes / 89,793 edges, matching the AdaPert appendix's statistics. Exact AdaPert data/implementation equivalence is still not claimed. See `ADAPERT_RECONSTRUCTION.md` for every declared assumption.

Observed at 08:04 UTC: AdaPert training had completed 250 of 1,746 minibatches in epoch 1, loss 0.25160 after initial loss 3.39569, about 4.75 GiB GPU process memory and 93% utilization. This is training progress, not validation success. The full predictor has 7,717,768 parameters and does not use a MIL teacher or response memory. The stage limit is 60 epochs or 6,600 seconds; total native campaign limit is 20,400 seconds. Native scores cannot qualify for the 0.620 RICO target. Per-epoch model/optimizer/RNG checkpoints and validation histories are being written under `/home/machina/paper-reproductions-20260926/adapert_first/36228538641`.

An eight-check hourly automation now follows actual run state, reports failures or completed stages, preserves/resumes work rather than duplicating fits, and requires native-versus-RICO score separation. Production remains unchanged.
