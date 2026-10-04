# Regulatory region graph: first pilot

The new gene/region graph did not improve the matched student seed. It remains
experimental; the frozen full joint heterogeneous model is unchanged.

| Student seed 123460, fixed teacher | TUNE PD | HOLD PD |
| --- | ---: | ---: |
| Full joint heterogeneous reference | 0.662507760 | 0.618852720 |
| Regulatory region graph | 0.661261859 | 0.618363325 |
| Difference | -0.001245900 | -0.000489396 |

The reference's three-student-seed HOLD mean remains **0.620143437**. This pilot
is one seed, not a new three-seed mean. HOLD is a development set. No ensemble,
calibration sweep, production promotion, or checkpoint replay was performed.

## What was run

- Code: `7b53262acf876b8cd9c85bcbdadd78249283bf9b`.
- [Successful action 36666594835](https://github.com/pvd232/rico-rebuild/actions/runs/36666594835).
- Expanded split: 1,703 FIT / 82 TUNE / 272 HOLD; historical treated cells and
  current 5-MAD controls. Same teacher, 16 student epochs, losses, optimizer,
  donor withholding and saved inference policy as the reference.
- Shared initialization and training-stream hashes exactly match the saved
  reference. Training took 878 seconds on `mantra-rico-l4`.
- Checkpoint SHA256:
  `10a3eea829ad26514fb60453eacbb14e0296a011ce59d6c058a1d0bf3d426a08`.

Two joint graph layers integrate 2,057 gene nodes and 7,378 region nodes through
the eight existing relations plus occupancy, reverse occupancy, cis regulation
and reverse cis traversal. There are 14,911 regulator-region edges, 8,017
region-gene edges, and 55 connected tracked regulators. New paths imply 8,671
nonself regulator-target pairs outside the curated GRN. These are candidate
occupancy paths, not validated signed regulatory edges.

Published K562 ABC links supply measured accessibility, H3K27ac and Hi-C evidence.
The rE2G table was archived but not used. Distal assignments use published ABC
links, not nearest-gene assignment. Region encoders consume separate AG ATAC,
histone and binding profiles plus measured ABC evidence. Gene nodes retain
observed FIT responses, GenePT and the Family64 KNN fallback; query/withheld
responses are excluded before all gene seeding.

## Gradients and magnitudes

No gradients clipped in 224 steps; maximum total gradient L2 was 0.509777.
AG and region encoder groups first received nonzero gradients at step 2, after
the inherited zero graph-to-student output projection began learning. Gates
ranged from 0.8823 to 1.8125, without saturation at the recorded thresholds.

| Group | Maximum gradient L2 | Maximum gradient RMS | Final gradient/parameter L2 ratio |
| --- | ---: | ---: | ---: |
| AG ATAC encoder | 0.007544 | 0.000306 | 0.001152 |
| AG histone encoder | 0.022568 | 0.000312 | 0.003389 |
| AG binding encoder | 0.025878 | 0.000065 | 0.003021 |
| AG occupancy gate | 0.001275 | 0.000031 | 0.000138 |
| Cis edge gate | 0.013058 | 0.000815 | 0.001377 |
| Region fusion | 0.037832 | 0.000412 | 0.003982 |
| GenePT | 0.057566 | 0.000899 | 0.034445 |

Final diagnostic-batch input RMS was 0.8901 ATAC, 0.8678 histone and 0.8587
binding. Binding has many more dimensions, so its larger input L2 does not
establish dominance. Its input-gradient RMS was 2.70e-8, versus 1.17e-6 ATAC
and 3.33e-7 histone. There is no observed magnitude explosion.

In the final diagnostic batch, alignment gradients were larger than the other
individual loss gradients across the added encoders. The occupancy gate's
retrieval/alignment gradient cosine was -0.381; the cis gate's was +0.958.
These are batch-specific observations, not a demonstrated cause of the score
change. The full per-loss, per-step, activation and update records are retained.

## Error profile

HOLD changes by response-magnitude bins, whose thresholds come from FIT:

| Response bin | HOLD targets | PD difference |
| --- | ---: | ---: |
| Q1 | 15 | -0.002447 |
| Q2 | 47 | -0.001174 |
| Q3 | 102 | -0.000323 |
| Q4 | 108 | -0.000077 |

Tracked regulators improved by +0.004481, but there are only five on HOLD.
Other targets regressed by -0.000582. Targets with any missing AG region changed
by -0.000032 (n=152), while those with all linked regions covered changed by
-0.001069 (n=120). These overlapping descriptive partitions are not causal
comparisons. Missing distal AG coverage alone does not explain this regression.
HGNC-family and prediction/truth magnitude profiles are in `analysis.json`.

## AG coverage and next acquisition

The pilot uses the existing AG cache: 5,411 of 7,378 regions have profiles;
1,967 are explicitly masked. Each region uses a 2-kb context with 16 bins and
317 channels (1 ATAC, 10 histone, 306 binding). Occupancy candidates use peaks
over this context, which can extend beyond the published ABC element itself.
The fixed FIT 95th-percentile rule is operational sparsification, not a binding
significance threshold. This compound graph experiment does not isolate AG gain.

`AG_acquisition_plan.json` defines bounded GRCh38, 1-Mb requests: 659 windows
for missing regions or 959 for a coherent replacement of all regions. No new
AG predictions were made. The legacy API version was not recorded, so a fresh
cache must pin the model/SDK and actual channel metadata; current channel order
must not be substituted into the old cache. Model-specific channel counts may
require encoder dimensions and FIT normalization to be rebuilt.

The supplied encrypted environment bundle was downloaded and its SHA256 matched
the archive manifest. It contains an AG credential, but the matching age private
identity has not been located. Wider acquisition remains blocked on decryption.
No secret values or decrypted environment files are included in these artifacts.

## Artifacts

`analysis.json`, `asset_receipt.json`, `graph_size.json` and
`cloud_results.ref.json` accompany this report. The successful action archived
43 files (260,308,395 bytes), including model outputs, gradient logs, source
tables and acquisition plans, in Viper:

```
bucket: mantra-mlfg-prod-uscentral1-8e7a
prefix: viper
owner: pvd232
workspace: rico_rebuild
revision: 81f0dc047f4c914940c81107dddb49d97bb20a26b4118d4597f9d4f8e2ec7ed6
```

There was no independent remote readback or checkpoint replay. The summary
tools are committed at `87075c82c533cdc7ce94ada69dae79abe7ac395a`.
