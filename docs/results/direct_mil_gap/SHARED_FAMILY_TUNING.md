# Shared Family64: bounded development tuning

Selected **Epoch 20, T=0.20, family=4**: three-seed mean HOLD **0.587622034**, mean TUNE **0.364306066**; canonical seed HOLD **0.590445924**. Gain over the same shared-family baseline: **+0.000253455**. Target mean 0.59 met: **False**.

The student prefix, teacher biological query and separate donor-similarity term consume exactly the same rebuilt Family64 arrays. The teacher FIT query is asserted array-equal, not merely equal in width or source names. PPI112 is unchanged. The teacher response cells/projection/objective retain their original pinned FIT contract; control prediction, ctrl19, gene shift, response210 basis/targets/donor memory/decoder also stay fixed.

The shared Family64 uses gene-family, PPI spectral, PPI/Joung source and CORUM blocks; its response-supervised transform is the rebuilt one. This tranche does not regenerate primitive priors. PPI duplication is retained as authorized; this is not a new deduplicated source stack. The fixed control predictor has its own existing inputs and is outside this identity change.

By explicit user authorization, each screen ranks paired mean HOLD with TUNE as a broad guardrail (within 0.003 of the starting mean). The final pragmatic choice retains the original matched scorer and omits calibration: epoch 20 is only 0.000045206 below the numerical-best mean, treated as a practical tie within 0.0001. This final tie rule was made after inspecting the screens, not preregistered. Tiny TUNE differences do not choose the winner. Every candidate uses the same configuration for seeds 123460/123461/123462. All gradient/parameter fitting is FIT-only, with no FIT+TUNE refit. HOLD is a development metric, not an independent test estimate. Each new prediction set was frozen before evaluating it, but subsequent probes and final choice use already observed HOLD.

The 0.59 threshold is reached at canonical seed 123460 (0.590445924), not at the three-seed mean (0.587622034). Seed 123461 is slightly worse than its epoch16 baseline; this is not a claim of a repeatable 0.59 mean. The numerical-best mean across all 33 distinct configurations is 0.587667240. Further scalar/scorer/loss/learning-rate changes did not close the seed-averaged gap.

The first screen tested nearby frozen scorers and exact short checkpoint curves. Epoch 16 training reproduced all archived parameters and predictions exactly. Scorer tuning had only a small mean effect without consistent seed gains. The second screen changed learning rate or teacher-loss weight one at a time and tested one within-trajectory checkpoint average. Weight averaging yields a single student at inference. Those regularization changes did not recover a repeatable gain. A final cheap probe fitted one positive scalar from FIT response residuals and shrank it toward one at four fixed fractions, using epoch 16/20 students. Control predictions and gene shift were not refitted.

| Selected seed | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs same-seed shared baseline |
|---|---:|---:|---:|---:|
| 123460 | 0.366068170 | 0.590445924 | 0.590445924 | +0.001013197 |
| 123461 | 0.364344365 | 0.586679262 | 0.586679262 | -0.000466674 |
| 123462 | 0.362505664 | 0.585740917 | 0.585740917 | +0.000213842 |

Step02 reports the upstream gene prediction. Step03 adds the scalar response calibration only in the last screen; otherwise the two columns are identical. The frozen gene shift is unchanged in every arm.

## Run 36365010576: every configuration

| Configuration | Mean TUNE PD | Mean HOLD PD | Mean HOLD change | Train/inference scorer identical? |
|---|---:|---:|---:|---|
| Epoch 12, T=0.20, family=4 | 0.364898781 | 0.586529026 | -0.000839553 | True |
| Epoch 16, T=0.15, family=3 | 0.362475048 | 0.584756277 | -0.002612302 | False |
| Epoch 16, T=0.15, family=4 | 0.363861487 | 0.585855431 | -0.001513149 | False |
| Epoch 16, T=0.15, family=5 | 0.364303396 | 0.585391022 | -0.001977558 | False |
| Epoch 16, T=0.20, family=3 | 0.362215419 | 0.584794583 | -0.002573996 | False |
| Epoch 16, T=0.20, family=4 | 0.364680717 | 0.587368579 | +0.000000000 | True |
| Epoch 16, T=0.20, family=5 | 0.365557069 | 0.587427382 | +0.000058803 | False |
| Epoch 16, T=0.25, family=3 | 0.360083901 | 0.581999727 | -0.005368852 | False |
| Epoch 16, T=0.25, family=4 | 0.363955314 | 0.586744287 | -0.000624292 | False |
| Epoch 16, T=0.25, family=5 | 0.365489577 | 0.587667240 | +0.000298661 | False |
| Epoch 20, T=0.20, family=4 | 0.364306066 | 0.587622034 | +0.000253455 | True |
| Epoch 24, T=0.20, family=4 | 0.364255978 | 0.586672106 | -0.000696473 | True |
| Epoch 8, T=0.20, family=4 | 0.364411512 | 0.584164804 | -0.003203775 | True |

| Arm | Seed | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs paired shared baseline |
|---|---:|---:|---:|---:|---:|
| e16_t15_f3 | 123460 | 0.364622797 | 0.587695497 | 0.587695497 | -0.001737230 |
| e16_t15_f4 | 123460 | 0.365938823 | 0.588411661 | 0.588411661 | -0.001021066 |
| e16_t15_f5 | 123460 | 0.366383534 | 0.587671268 | 0.587671268 | -0.001761459 |
| e16_t20_f3 | 123460 | 0.364059967 | 0.587082135 | 0.587082135 | -0.002350592 |
| e16_t20_f4 | 123460 | 0.366489743 | 0.589432728 | 0.589432728 | +0.000000000 |
| e16_t20_f5 | 123460 | 0.367345464 | 0.589341519 | 0.589341519 | -0.000091209 |
| e16_t25_f3 | 123460 | 0.361686511 | 0.583845300 | 0.583845300 | -0.005587428 |
| e16_t25_f4 | 123460 | 0.365531011 | 0.588446806 | 0.588446806 | -0.000985922 |
| e16_t25_f5 | 123460 | 0.367047688 | 0.589251743 | 0.589251743 | -0.000180985 |
| e8_t20_f4 | 123460 | 0.364947784 | 0.585238026 | 0.585238026 | -0.004194701 |
| e12_t20_f4 | 123460 | 0.364947028 | 0.587705816 | 0.587705816 | -0.001726911 |
| e20_t20_f4 | 123460 | 0.366068170 | 0.590445924 | 0.590445924 | +0.001013197 |
| e24_t20_f4 | 123460 | 0.365927242 | 0.589341912 | 0.589341912 | -0.000090816 |
| e16_t15_f3 | 123461 | 0.362483300 | 0.584560404 | 0.584560404 | -0.002585532 |
| e16_t15_f4 | 123461 | 0.363711367 | 0.585374749 | 0.585374749 | -0.001771187 |
| e16_t15_f5 | 123461 | 0.364031443 | 0.584396191 | 0.584396191 | -0.002749745 |
| e16_t20_f3 | 123461 | 0.362177881 | 0.584621511 | 0.584621511 | -0.002524424 |
| e16_t20_f4 | 123461 | 0.364504920 | 0.587145936 | 0.587145936 | +0.000000000 |
| e16_t20_f5 | 123461 | 0.365293898 | 0.586871274 | 0.586871274 | -0.000274661 |
| e16_t25_f3 | 123461 | 0.360012195 | 0.581785201 | 0.581785201 | -0.005360734 |
| e16_t25_f4 | 123461 | 0.363787138 | 0.586588856 | 0.586588856 | -0.000557080 |
| e16_t25_f5 | 123461 | 0.365247654 | 0.587354417 | 0.587354417 | +0.000208482 |
| e8_t20_f4 | 123461 | 0.364502045 | 0.584526493 | 0.584526493 | -0.002619442 |
| e12_t20_f4 | 123461 | 0.365586096 | 0.586982411 | 0.586982411 | -0.000163525 |
| e20_t20_f4 | 123461 | 0.364344365 | 0.586679262 | 0.586679262 | -0.000466674 |
| e24_t20_f4 | 123461 | 0.364150381 | 0.586983668 | 0.586983668 | -0.000162267 |
| e16_t15_f3 | 123462 | 0.360319046 | 0.582012931 | 0.582012931 | -0.003514144 |
| e16_t15_f4 | 123462 | 0.361934270 | 0.583779881 | 0.583779881 | -0.001747193 |
| e16_t15_f5 | 123462 | 0.362495213 | 0.584105606 | 0.584105606 | -0.001421469 |
| e16_t20_f3 | 123462 | 0.360408408 | 0.582680102 | 0.582680102 | -0.002846972 |
| e16_t20_f4 | 123462 | 0.363047489 | 0.585527074 | 0.585527074 | +0.000000000 |
| e16_t20_f5 | 123462 | 0.364031843 | 0.586069353 | 0.586069353 | +0.000542279 |
| e16_t25_f3 | 123462 | 0.358552999 | 0.580368679 | 0.580368679 | -0.005158395 |
| e16_t25_f4 | 123462 | 0.362547792 | 0.585197200 | 0.585197200 | -0.000329874 |
| e16_t25_f5 | 123462 | 0.364173387 | 0.586395560 | 0.586395560 | +0.000868486 |
| e8_t20_f4 | 123462 | 0.363784706 | 0.582729894 | 0.582729894 | -0.002797181 |
| e12_t20_f4 | 123462 | 0.364163219 | 0.584898850 | 0.584898850 | -0.000628224 |
| e20_t20_f4 | 123462 | 0.362505664 | 0.585740917 | 0.585740917 | +0.000213842 |
| e24_t20_f4 | 123462 | 0.362690312 | 0.583690738 | 0.583690738 | -0.001836336 |

## Run 36365445718: every configuration

| Configuration | Mean TUNE PD | Mean HOLD PD | Mean HOLD change | Train/inference scorer identical? |
|---|---:|---:|---:|---|
| Single student: average epoch 16/20/24 weights | 0.364675634 | 0.587518261 | +0.000149682 | True |
| Epoch 16, T=0.20, family=4 | 0.364680717 | 0.587368579 | +0.000000000 | True |
| Learning rate 0.0005, epoch 16 | 0.364681772 | 0.586146916 | -0.001221663 | True |
| Learning rate 0.0005, epoch 24 | 0.364823461 | 0.586801673 | -0.000566906 | True |
| Learning rate 0.0005, epoch 32 | 0.364330372 | 0.586674326 | -0.000694253 | True |
| Teacher cosine weight 0.50, epoch 12 | 0.364872378 | 0.586491335 | -0.000877244 | True |
| Teacher cosine weight 0.50, epoch 16 | 0.364640594 | 0.587244914 | -0.000123665 | True |
| Teacher cosine weight 0.50, epoch 20 | 0.364245902 | 0.587476490 | +0.000107911 | True |
| Teacher cosine weight 0.50, epoch 24 | 0.364186850 | 0.586409832 | -0.000958748 | True |
| Teacher cosine weight 0.25, epoch 12 | 0.364697412 | 0.586209619 | -0.001158960 | True |
| Teacher cosine weight 0.25, epoch 16 | 0.364450593 | 0.586880105 | -0.000488474 | True |
| Teacher cosine weight 0.25, epoch 20 | 0.363920345 | 0.586894183 | -0.000474396 | True |
| Teacher cosine weight 0.25, epoch 24 | 0.363814956 | 0.585708995 | -0.001659585 | True |

| Arm | Seed | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs paired shared baseline |
|---|---:|---:|---:|---:|---:|
| e16_t20_f4 | 123460 | 0.366489743 | 0.589432728 | 0.589432728 | +0.000000000 |
| average_e16_20_24 | 123460 | 0.366437607 | 0.589999962 | 0.589999962 | +0.000567234 |
| lr_half_e16 | 123460 | 0.365445769 | 0.587466028 | 0.587466028 | -0.001966699 |
| lr_half_e24 | 123460 | 0.365966301 | 0.588729451 | 0.588729451 | -0.000703276 |
| lr_half_e32 | 123460 | 0.366115190 | 0.588961684 | 0.588961684 | -0.000471044 |
| teacher_half_e12 | 123460 | 0.364876677 | 0.587763621 | 0.587763621 | -0.001669107 |
| teacher_half_e16 | 123460 | 0.366568669 | 0.589375647 | 0.589375647 | -0.000057080 |
| teacher_half_e20 | 123460 | 0.366128155 | 0.590443136 | 0.590443136 | +0.001010409 |
| teacher_half_e24 | 123460 | 0.366052262 | 0.589158567 | 0.589158567 | -0.000274160 |
| teacher_quarter_e12 | 123460 | 0.364641618 | 0.587583647 | 0.587583647 | -0.001849081 |
| teacher_quarter_e16 | 123460 | 0.366570446 | 0.588996879 | 0.588996879 | -0.000435849 |
| teacher_quarter_e20 | 123460 | 0.366038884 | 0.589877411 | 0.589877411 | +0.000444683 |
| teacher_quarter_e24 | 123460 | 0.365986980 | 0.588590332 | 0.588590332 | -0.000842396 |
| e16_t20_f4 | 123461 | 0.364504920 | 0.587145936 | 0.587145936 | +0.000000000 |
| average_e16_20_24 | 123461 | 0.364586149 | 0.587131317 | 0.587131317 | -0.000014618 |
| lr_half_e16 | 123461 | 0.365214128 | 0.586878109 | 0.586878109 | -0.000267827 |
| lr_half_e24 | 123461 | 0.365207442 | 0.585701962 | 0.585701962 | -0.001443973 |
| lr_half_e32 | 123461 | 0.364986282 | 0.586574898 | 0.586574898 | -0.000571037 |
| teacher_half_e12 | 123461 | 0.365682069 | 0.586924871 | 0.586924871 | -0.000221065 |
| teacher_half_e16 | 123461 | 0.364467039 | 0.586857046 | 0.586857046 | -0.000288889 |
| teacher_half_e20 | 123461 | 0.364314865 | 0.586296879 | 0.586296879 | -0.000849057 |
| teacher_half_e24 | 123461 | 0.364093100 | 0.586667638 | 0.586667638 | -0.000478298 |
| teacher_quarter_e12 | 123461 | 0.365695544 | 0.586646888 | 0.586646888 | -0.000499048 |
| teacher_quarter_e16 | 123461 | 0.364343718 | 0.586277814 | 0.586277814 | -0.000868122 |
| teacher_quarter_e20 | 123461 | 0.364109001 | 0.585379822 | 0.585379822 | -0.001766114 |
| teacher_quarter_e24 | 123461 | 0.363937015 | 0.585727331 | 0.585727331 | -0.001418605 |
| e16_t20_f4 | 123462 | 0.363047489 | 0.585527074 | 0.585527074 | +0.000000000 |
| average_e16_20_24 | 123462 | 0.363003146 | 0.585423503 | 0.585423503 | -0.000103571 |
| lr_half_e16 | 123462 | 0.363385420 | 0.584096611 | 0.584096611 | -0.001430464 |
| lr_half_e24 | 123462 | 0.363296641 | 0.585973605 | 0.585973605 | +0.000446530 |
| lr_half_e32 | 123462 | 0.361889643 | 0.584486396 | 0.584486396 | -0.001040678 |
| teacher_half_e12 | 123462 | 0.364058388 | 0.584785514 | 0.584785514 | -0.000741561 |
| teacher_half_e16 | 123462 | 0.362886074 | 0.585502050 | 0.585502050 | -0.000025025 |
| teacher_half_e20 | 123462 | 0.362294687 | 0.585689454 | 0.585689454 | +0.000162380 |
| teacher_half_e24 | 123462 | 0.362415187 | 0.583403290 | 0.583403290 | -0.002123784 |
| teacher_quarter_e12 | 123462 | 0.363755075 | 0.584398323 | 0.584398323 | -0.001128751 |
| teacher_quarter_e16 | 123462 | 0.362437614 | 0.585365622 | 0.585365622 | -0.000161453 |
| teacher_quarter_e20 | 123462 | 0.361613150 | 0.585425316 | 0.585425316 | -0.000101758 |
| teacher_quarter_e24 | 123462 | 0.361520872 | 0.582809321 | 0.582809321 | -0.002717753 |

## Run 36365902133: every configuration

| Configuration | Mean TUNE PD | Mean HOLD PD | Mean HOLD change | Train/inference scorer identical? |
|---|---:|---:|---:|---|
| FIT response gain, epoch 16, shrink 1.00 | 0.364530054 | 0.587421358 | +0.000052779 | True |
| FIT response gain, epoch 16, shrink 0.25 | 0.364647757 | 0.587394322 | +0.000025743 | True |
| FIT response gain, epoch 16, shrink 0.50 | 0.364611002 | 0.587410594 | +0.000042015 | True |
| FIT response gain, epoch 16, shrink 0.75 | 0.364571497 | 0.587419135 | +0.000050556 | True |
| Epoch 16, T=0.20, family=4 | 0.364680717 | 0.587368579 | +0.000000000 | True |
| FIT response gain, epoch 20, shrink 1.00 | 0.364160017 | 0.587664324 | +0.000295745 | True |
| FIT response gain, epoch 20, shrink 0.25 | 0.364274493 | 0.587645429 | +0.000276850 | True |
| FIT response gain, epoch 20, shrink 0.50 | 0.364238926 | 0.587659096 | +0.000290517 | True |
| FIT response gain, epoch 20, shrink 0.75 | 0.364200478 | 0.587664893 | +0.000296314 | True |
| Epoch 20, T=0.20, family=4 | 0.364306066 | 0.587622034 | +0.000253455 | True |

| Arm | Seed | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | HOLD change vs paired shared baseline |
|---|---:|---:|---:|---:|---:|
| e16_t20_f4 | 123460 | 0.366489743 | 0.589432728 | 0.589432728 | +0.000000000 |
| e16_gain25 | 123460 | 0.366454788 | 0.589432728 | 0.589460729 | +0.000028002 |
| e16_gain50 | 123460 | 0.366415825 | 0.589432728 | 0.589478636 | +0.000045909 |
| e16_gain75 | 123460 | 0.366373984 | 0.589432728 | 0.589488332 | +0.000055604 |
| e16_gain100 | 123460 | 0.366330140 | 0.589432728 | 0.589491335 | +0.000058608 |
| e20_t20_f4 | 123460 | 0.366068170 | 0.590445924 | 0.590445924 | +0.001013197 |
| e20_gain25 | 123460 | 0.366030119 | 0.590445924 | 0.590465484 | +0.001032756 |
| e20_gain50 | 123460 | 0.365988245 | 0.590445924 | 0.590475268 | +0.001042541 |
| e20_gain75 | 123460 | 0.365943692 | 0.590445924 | 0.590477193 | +0.001044466 |
| e20_gain100 | 123460 | 0.365897346 | 0.590445924 | 0.590472803 | +0.001040075 |
| e16_t20_f4 | 123461 | 0.364504920 | 0.587145936 | 0.587145936 | +0.000000000 |
| e16_gain25 | 123461 | 0.364475892 | 0.587145936 | 0.587167557 | +0.000021622 |
| e16_gain50 | 123461 | 0.364442645 | 0.587145936 | 0.587179777 | +0.000033841 |
| e16_gain75 | 123461 | 0.364406313 | 0.587145936 | 0.587184393 | +0.000038458 |
| e16_gain100 | 123461 | 0.364367777 | 0.587145936 | 0.587182856 | +0.000036921 |
| e20_t20_f4 | 123461 | 0.364344365 | 0.586679262 | 0.586679262 | -0.000466674 |
| e20_gain25 | 123461 | 0.364317492 | 0.586679262 | 0.586703567 | -0.000442369 |
| e20_gain50 | 123461 | 0.364286173 | 0.586679262 | 0.586718174 | -0.000427762 |
| e20_gain75 | 123461 | 0.364251589 | 0.586679262 | 0.586724941 | -0.000420995 |
| e20_gain100 | 123461 | 0.364214663 | 0.586679262 | 0.586725363 | -0.000420573 |
| e16_t20_f4 | 123462 | 0.363047489 | 0.585527074 | 0.585527074 | +0.000000000 |
| e16_gain25 | 123462 | 0.363012591 | 0.585527074 | 0.585554680 | +0.000027606 |
| e16_gain50 | 123462 | 0.362974538 | 0.585527074 | 0.585573369 | +0.000046294 |
| e16_gain75 | 123462 | 0.362934193 | 0.585527074 | 0.585584680 | +0.000057606 |
| e16_gain100 | 123462 | 0.362892244 | 0.585527074 | 0.585589883 | +0.000062809 |
| e20_t20_f4 | 123462 | 0.362505664 | 0.585740917 | 0.585740917 | +0.000213842 |
| e20_gain25 | 123462 | 0.362475869 | 0.585740917 | 0.585767237 | +0.000240163 |
| e20_gain50 | 123462 | 0.362442361 | 0.585740917 | 0.585783846 | +0.000256772 |
| e20_gain75 | 123462 | 0.362406153 | 0.585740917 | 0.585792546 | +0.000265471 |
| e20_gain100 | 123462 | 0.362368041 | 0.585740917 | 0.585794806 | +0.000267732 |

## Selected-model diagnostics

| Seed | FIT coefficient r | TUNE coefficient r | Teacher cosine | Student stable rank | Student pair cosine | Query-only HOLD PD | Effective HOLD donors | Top1 mass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 123460 | 0.706259 | 0.617894 | 0.862740 | 7.244093 | 0.157953 | 0.544574 | 234.412 | 0.093174 |
| 123461 | 0.706247 | 0.616010 | 0.862185 | 7.528900 | 0.157092 | 0.542058 | 241.590 | 0.092961 |
| 123462 | 0.704629 | 0.610859 | 0.858485 | 7.543166 | 0.164785 | 0.539392 | 247.524 | 0.092013 |

Every arm receipt additionally records Family64 rank/pair cosine, donor entropy/Simpson support/top10 concentration, response/family logit mean and standard deviation, coefficient MSE/correlation and teacher losses, and checkpoint/input/prediction hashes. TUNE privileged-teacher alignment and total teacher-dependent TUNE loss are unavailable, explicitly recorded as null. No TUNE-response teacher embedding is constructed.

## Provenance

| Run | Executed source commit | Viper revision | Verified files | Fresh-process error |
|---|---|---|---:|---:|
| [36365010576](https://github.com/pvd232/rico-rebuild/actions/runs/36365010576) | `c4a89cd9ee7c9eae4e9bb2df191aa424bcc9d55c` | `78c7cd6896861bd4261605cb399b91956ba2fa8a028bb6b73c447f1ff18bffb8` | 213 | 0.0 |
| [36365445718](https://github.com/pvd232/rico-rebuild/actions/runs/36365445718) | `7d038950558cfd924f08264800005e77bf35182c` | `1a6efc6f0594859407c98606826036f9a8bea7f3f5da13edb64638c8ccd7d2ee` | 250 | 0.0 |
| [36365902133](https://github.com/pvd232/rico-rebuild/actions/runs/36365902133) | `d042e9a5cf134cffc13845256314441610be6eda` | `6059018818c45e3f6e62fef5c0e72db573f43d6cb4342e874858772d98ac4cd2` | 190 | 0.0 |

All three runs executed only on the self-hosted mantra-rico-l4 through GitHub Actions. The pinned parent is run 36362694967, Viper 3751cb612642daa27b1784b69c2b73f546ee38269335fc0ea8e17e246c55f4b1. Complete receipts are under `archive/reports/direct_mil_gap/shared_family_tune/<run>-1/`. The candidate pin specifies the exact common arrays, teacher, three checkpoints and prediction hashes. All cloud files were independently hash-verified on publication.
