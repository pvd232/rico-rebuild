# Spectral-G short continuations

Best HOLD remains the calibrated original checkpoint: **0.5798165064**. None of twelve newly trained checkpoints exceeds it. FIT loss decreases while HOLD generally decreases. All 26 readouts and selected predictions replay exactly; original baseline drift is zero.

| Configuration | HOLD | TUNE |
|---|---:|---:|
| baseline_original | 0.5791774796 | 0.3480774938 |
| baseline_calibrated | 0.5798165064 | 0.3474403819 |
| lr0.0001_e1_original | 0.5792708678 | 0.3481854542 |
| lr0.0001_e1_calibrated | 0.5798123115 | 0.3474663759 |
| lr0.0001_e2_original | 0.5788826550 | 0.3482699908 |
| lr0.0001_e2_calibrated | 0.5794323907 | 0.3475463375 |
| lr0.0001_e4_original | 0.5791518192 | 0.3485099935 |
| lr0.0001_e4_calibrated | 0.5796878695 | 0.3477695177 |
| lr0.0001_e8_original | 0.5791522461 | 0.3483380644 |
| lr0.0001_e8_calibrated | 0.5796862293 | 0.3475716405 |
| lr0.0003_e1_original | 0.5787770841 | 0.3481880186 |
| lr0.0003_e1_calibrated | 0.5793537729 | 0.3474356034 |
| lr0.0003_e2_original | 0.5787866260 | 0.3485469748 |
| lr0.0003_e2_calibrated | 0.5792748814 | 0.3477911575 |
| lr0.0003_e4_original | 0.5790424289 | 0.3485502301 |
| lr0.0003_e4_calibrated | 0.5795434622 | 0.3477743816 |
| lr0.0003_e8_original | 0.5789712578 | 0.3482212180 |
| lr0.0003_e8_calibrated | 0.5795140694 | 0.3474240642 |
| lr0.001_e1_original | 0.5782758880 | 0.3482390874 |
| lr0.001_e1_calibrated | 0.5789462992 | 0.3474349714 |
| lr0.001_e2_original | 0.5788407781 | 0.3485396550 |
| lr0.001_e2_calibrated | 0.5793397725 | 0.3478509954 |
| lr0.001_e4_original | 0.5778161049 | 0.3482642554 |
| lr0.001_e4_calibrated | 0.5783931580 | 0.3474118058 |
| lr0.001_e8_original | 0.5781350246 | 0.3480070057 |
| lr0.001_e8_calibrated | 0.5786383206 | 0.3471047171 |

Run [36303101869](https://github.com/pvd232/rico-rebuild/actions/runs/36303101869), source bfdb66e8825229279946afc416e0f96a1957a1d2. HOLD selection is explicit; teacher and original scoring population are unchanged. This negative result motivates aligned retrieval-scorer retraining, rather than further continuation.
