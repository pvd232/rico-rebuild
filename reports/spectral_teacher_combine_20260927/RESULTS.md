# Teacher and spectral-G combinations

**FiLM + spectral G reaches HOLD0.5799462989**, up0.0001297924 versus the calibrated original teacher. It remains0.0000537011 below0.58. The mean-pooling teacher does not improve the baseline. All14 readouts, all3 teachers and all7 student checkpoints replay exactly. Original baseline drift is zero.

| Configuration | HOLD | TUNE |
|---|---:|---:|
| baseline_original | 0.5791774796 | 0.3480774938 |
| baseline_calibrated | 0.5798165064 | 0.3474403819 |
| film_e8_original | 0.5773010952 | 0.3497217418 |
| film_e8_calibrated | 0.5780633853 | 0.3489259045 |
| film_e12_original | 0.5779544973 | 0.3485217127 |
| film_e12_calibrated | 0.5787809071 | 0.3477486635 |
| film_e16_original | 0.5792246572 | 0.3488640340 |
| film_e16_calibrated | 0.5799462989 | 0.3481953401 |
| mean_pool_e8_original | 0.5770661567 | 0.3493181858 |
| mean_pool_e8_calibrated | 0.5778195581 | 0.3486183843 |
| mean_pool_e12_original | 0.5778954979 | 0.3478943446 |
| mean_pool_e12_calibrated | 0.5786537500 | 0.3472086090 |
| mean_pool_e16_original | 0.5791365260 | 0.3480405458 |
| mean_pool_e16_calibrated | 0.5797810529 | 0.3474048689 |

Run [36303929522](https://github.com/pvd232/rico-rebuild/actions/runs/36303929522), source5b2473cc255e261e00aa239c7c0eedbf1f41ea3c. HOLD selected the winner. The original scoring population, aligned5/4 scorer and spectral topology remain fixed.
