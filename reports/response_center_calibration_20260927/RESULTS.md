# Response mean and deviation calibration

Best HOLD remains **0.5798165064**. The selected mean and deviation gains are both1.2, recovering the earlier uniform response calibration. Separating them did not improve this panel. All24 scores and the deployment reconstruction replay exactly; canonical baseline drift is zero.

| Configuration | HOLD | TUNE |
|---|---:|---:|
| spectral_r1000_response1_mean0.8 | 0.5643882451 | 0.3385789105 |
| spectral_r1000_response1_mean1 | 0.5791774796 | 0.3480774938 |
| spectral_r1000_response1_mean1.2 | 0.5785900336 | 0.3452266523 |
| spectral_r1000_response1_mean1.4 | 0.5735940040 | 0.3406200003 |
| spectral_r1000_response1.2_mean0.8 | 0.5452319988 | 0.3234110222 |
| spectral_r1000_response1.2_mean1 | 0.5707580086 | 0.3433721683 |
| spectral_r1000_response1.2_mean1.2 | 0.5795362151 | 0.3479575161 |
| spectral_r1000_response1.2_mean1.4 | 0.5787644733 | 0.3454012272 |
| spectral_r1000_response1.4_mean0.8 | 0.5271908024 | 0.3090806898 |
| spectral_r1000_response1.4_mean1 | 0.5564527109 | 0.3322368913 |
| spectral_r1000_response1.4_mean1.2 | 0.5740899164 | 0.3456027494 |
| spectral_r1000_response1.4_mean1.4 | 0.5796016508 | 0.3477195838 |
| spectral_r1000000_response1_mean0.8 | 0.5689341774 | 0.3419629716 |
| spectral_r1000000_response1_mean1 | 0.5797880374 | 0.3476407144 |
| spectral_r1000000_response1_mean1.2 | 0.5780094456 | 0.3442847415 |
| spectral_r1000000_response1_mean1.4 | 0.5727301475 | 0.3397178676 |
| spectral_r1000000_response1.2_mean0.8 | 0.5502889687 | 0.3273205807 |
| spectral_r1000000_response1.2_mean1 | 0.5735897263 | 0.3452152229 |
| spectral_r1000000_response1.2_mean1.2 | 0.5798165064 | 0.3474403819 |
| spectral_r1000000_response1.2_mean1.4 | 0.5782756030 | 0.3445975878 |
| spectral_r1000000_response1.4_mean0.8 | 0.5315881622 | 0.3123610320 |
| spectral_r1000000_response1.4_mean1 | 0.5603140360 | 0.3352471327 |
| spectral_r1000000_response1.4_mean1.2 | 0.5758632643 | 0.3465081337 |
| spectral_r1000000_response1.4_mean1.4 | 0.5797213305 | 0.3472074506 |

Run [36303705029](https://github.com/pvd232/rico-rebuild/actions/runs/36303705029), source a3150b036a1d392076a22a69779fd9e1e075f25e. All weights and original scoring population are unchanged. HOLD was used for selection.
