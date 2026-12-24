# External evidence for RICO

The [reviewed journal](../JOURNAL.md) defines the comparisons. Each VIPER run here captures an externally produced record. Verification checks the archived bytes and execution of the capture stage. It does not attest to the underlying training, scoring or statistical claims.

## CPU pilot and transfer study

Run `01MAH33GSWRKBKAEERHH0FTAFS` imports the Stage 1 report, receipt, paired scores and journal alongside the transfer study and its two paired score tables at RICO revision `9535f63f`. [Stage specification](pilot.yaml) · [VIPER export](pilot.tgz) · [Capture source history](capture.bundle)

Unpack the export and call `viper.bundles.verify(Path("pilot"), expected_manifest_sha256="7fc356a78e677a981fa9751bd6db95b6fbb1965a81dd88a4ebfbd15c22404ec1")`. The isolated capture repository is preserved as a Git bundle at commit `9e6771c3ce8aa2807a20188df63d6f7f0dd5eda4`. Fetch HEAD from the bundle to inspect that source.

## K562 GPU work

Full native G retraining pairs original bags with repeated selected means at seeds 123464, 123465 and 123466. The replacement happens after membership selection. Each arm starts with fresh weights. The recipe uses 25 teacher epochs followed by 16 student epochs. HOLD outcomes remain outside the training workers.

The rebuilt FIT extract contains 239,844 treated cells and 10,462 eligible controls across 48 GEM groups. The worker verifies the float32 matrix and barcode index before use.

| Input | SHA-256 |
|---|---|
| Slim atlas | 33c19fad7d9348260cebb1c852c0a5e28cb050e63a82b2230157198e3324b680 |
| FIT plus control matrix | 4fb2ef871196224576a7a5be7b4644bc4727f829f4d36582dab17e7e12e5026c |
| Axes | d8e359e7b43660f9938e376b5bb57af15988e420dae7745a6055424e355680b4 |

The first depth series uses pooled controls and nested caps. At one cell the within-bag variance is undefined, so the off-basis readout has uniform reliability. Treat this series as conditional on the archived architecture, fixed covariates and loss scaling. A fully refitted OT acquisition curve requires separate matching and preprocessing. A GEM difference alone cannot attribute an improvement to transport.

## GPU snapshot 01

[Scores](gpu01.csv) · [External declaration](gpu01.yaml) · [Source, input hashes and receipts](gpu01.zip) · [Verified export](gpu01.tgz) · [Run and manifest digest](gpu01.txt)

The first full MIL pair at seed 123464 gave the following adjusted scores. With mean donor keys, original training minus repeated-mean training was +0.000205 on TUNE and −0.000783 on HOLD. The single pair does not establish equivalence or a direction of effect.

| Training | Donor keys | TUNE | HOLD |
|---|---|---:|---:|
| Original | Original | .671177 | .632128 |
| Original | Mean | .671426 | .631910 |
| Mean | Original | .670398 | .632391 |
| Mean | Mean | .671221 | .632693 |

The Hopfield breadth sweep refits a ridge Family64 prior, 128-dimensional FIT response basis, keys, entropy-calibrated teacher and encoder on each retained set of matched responses. The responses and control population are held fixed at the preprocessing boundary. The prior uses the archived annotation matrix. Treat this as a perturbation-budget curve conditional on those inputs. The prior swap study remains separate. At 1,703 genes each draw is identical, so the three optimizer fits are counted once.

| FIT genes | Fits | Mean TUNE | Mean HOLD |
|---:|---:|---:|---:|
| 426 | 9 | .565993 | .552429 |
| 852 | 9 | .616648 | .581487 |
| 1,277 | 9 | .643866 | .601184 |
| 1,703 | 3 | .654977 | .609723 |

The ZIP contains the score script and prediction hashes. Large archives are in the private worker recovery prefix recorded in objects.json. The OT and depth drivers in this snapshot document work in progress. Only rows in the CSV are scored results. Lost placements and partial downloads were retried. GPU 01 records external work at a snapshot in time.

## Same-GEM control refit

G was refit at epoch 16 for seeds 123464–123466 using the same-GEM control mean
(B) in place of unrestricted transport (O). The B refits used all 239,844 FIT
treated cells, the same 10,462 eligible controls, and the original cell bags.
The scorer used the same global-control TUNE and HOLD targets for both arms.
Values are reliability-adjusted Pearson delta.

| Seed | B TUNE | O TUNE | B HOLD | O HOLD | B − O HOLD |
|---|---:|---:|---:|---:|---:|
| 123464 | 0.670504 | 0.671177 | 0.627055 | 0.632128 | −0.005074 |
| 123465 | 0.666510 | 0.677545 | 0.626688 | 0.633875 | −0.007187 |
| 123466 | 0.670586 | 0.673092 | 0.627367 | 0.633602 | −0.006235 |
| Mean | 0.669200 | 0.673938 | 0.627036 | 0.633202 | −0.006165 |

Same-GEM averaging scored lower on both splits for every seed. This comparison
establishes a difference between B and O on this target. It leaves the source
of the OT gain open; the [lane-mass-preserving control](../../../docs/publish/README.md#five-training-references)
would isolate a different contrast.

VIPER fit dispatches: `01MAHWEAR87VZ7P1VZTGRRW9JC` and
`01MAHWEAR8E0Y18DE94582BAV1`. CUDA scoring runs: `01MAHWNJSYNTJNP7WMFXXGKF51`
and `01MAHWWB4W8SZ5B356D2PBX1B4`. The B driver computes its FIT response
initialization on CUDA; the archived O predictions come from the original
fitter. Checkpoint and prediction writes cross the host file boundary.
