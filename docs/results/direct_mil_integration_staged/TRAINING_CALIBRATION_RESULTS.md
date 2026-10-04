# Training calibration: 0.3x biological-head rate improves both endpoints

The two settings were tested directly: teacher duration15/25 epochs crossed
with biological-projection LR multipliers3,0.3,0.03. Every configuration used
the same teacher/student seeds123460, graph+GenePT package, student learning-rate
decay and fixed readout gain1. Student16/32 checkpoints were recorded for all.

Reducing H from3x to0.3x improved both TUNE and HOLD in all four matched
teacher-duration/student-checkpoint comparisons. Extending the teacher to25
improved TUNE in all six matched comparisons; its HOLD effect was mixed.
These comparisons share seeds and checkpoints and are not independent replications.

## Complete measured grid

| Teacher epochs | H LR multiplier | Student epochs | TUNE PD | HOLD PD |
|---:|---:|---:|---:|---:|
|15|3.0|16|0.365847861|0.589865710|
|15|3.0|32|0.365606191|0.589748678|
|15|0.3|16|0.366136687|0.590588279|
|15|0.3|32|0.365928611|**0.590766668**|
|15|0.03|16|0.366097477|0.589222067|
|15|0.03|32|0.366054091|0.589675696|
|25|3.0|16|0.366303766|0.589957157|
|25|3.0|32|0.365927495|0.589672238|
|25|0.3|16|0.366632033|0.590760248|
|25|0.3|32|0.366265309|0.590722257|
|25|0.03|16|**0.366681501**|0.589547360|
|25|0.03|32|0.366455981|0.589783326|

For reference, the established aligned baseline is TUNE0.366347762,
HOLD0.589589618.

The25-teacher/0.3x-H/16-student configuration improves that baseline by
**+0.000284271 TUNE and +0.001170631 HOLD**. Relative to the previous merged
16-epoch checkpoint it gains+0.000894539 HOLD. Its HOLD score is within0.00000642
of the highest observed HOLD in the grid, with substantially higher TUNE.
It is a strong development candidate, identified here with knowledge of HOLD.

## Selection distinction

The predeclared strict maximum-TUNE selection is instead
**teacher25 / H0.03x / student16**, TUNE0.366681501 and HOLD0.589547360.
It beats the0.3x candidate on TUNE by only0.000049468, but is lower on HOLD by
0.001212888. This selection was frozen before reading HOLD truth and is not
silently replaced with the more favorable HOLD candidate.

At fixed student32, maximum TUNE also selects teacher25/H0.03x:
TUNE0.366455981, HOLD0.589783326. The highest observed HOLD is0.590766668 at
teacher15/H0.3x/student32; it is an observed development maximum, not a
TUNE-selected result. No multi-seed confirmation or independent-test claim is made.

## Reproducibility and scope

Run [36541345625](https://github.com/pvd232/rico-rebuild/actions/runs/36541345625)
executed sourceeff582d7561cb0465b811d4a3ef82021caf054f7 on `mantra-rico-l4`.
The25-epoch teacher reproduced all tensors and keys of the original15-epoch
teacher exactly before continuing with the same optimizer. The anchor retains
its original fade through15 and stays at0.1 for16-25. The unchanged15/3x student
control reproduced model tensors, optimizer states and predictions exactly at
both16 and32. A separate process replayed all12 checkpoints and the25-epoch
teacher keys with maximum error0. All source input hashes remained unchanged.

Frozen populations, gene/perturbation axes,176D identity, Control64, cell
normalization, graph seeds, response210 frame, decoder, shift ridge10000, gain1,
FiLM, donor withholding, VarPro, W0.03x and temperature0.1x were unchanged.
No response-gain sweep was repeated. All parameter fitting used FIT; TUNE selected
the recorded configuration. HOLD is a development endpoint already used in
earlier experiments.

Raw outcomes, frozen selection, optimizer/checkpoint references and verification
are under [`runs/36541345625/`](../../../reports/direct_mil_integration_staged/runs/36541345625). The cloud receipt there points
to the verified numerical artifacts. Both the strict TUNE winner and the0.3x
development candidate are retained. No production pointer was promoted and
no additional experiment is queued.
