# All fixed-checkpoint intervention scores

Higher mean per-perturbation Pearson correlation (PD) is better. FIT is the full set, unlike the 128-query monitor in the training report. `drop` removes one channel from the full set; `only` retains it alone; `only_shuffled` retains only its permuted target pattern; `shuffle` permutes that channel within the full background. All weights and the AG backbone stay fixed.

| Intervention | FIT (all 1,703) | TUNE (82) | HOLD (272) |
|---|---:|---:|---:|
| full | 0.428293950 | 0.660475108 | 0.617112443 |
| off | 0.429686386 | 0.661665868 | 0.618171444 |
| RNA process targets — drop | 0.428358436 | 0.660624970 | 0.617275461 |
| RNA process targets — only | 0.429629576 | 0.661550018 | 0.618024478 |
| RNA process targets — only_shuffled | 0.429643428 | 0.661595193 | 0.618067648 |
| RNA process targets — shuffle | 0.428315759 | 0.660555699 | 0.617170969 |
| AG distal — drop | 0.429107737 | 0.660944027 | 0.617705879 |
| AG distal — only | 0.428818760 | 0.661132946 | 0.617548484 |
| AG distal — only_shuffled | 0.428832312 | 0.660881547 | 0.617451654 |
| AG distal — shuffle | 0.428284253 | 0.660182520 | 0.616997953 |
| AG proximal — drop | 0.428307727 | 0.660455076 | 0.617103819 |
| AG proximal — only | 0.429664198 | 0.661664737 | 0.618178904 |
| AG proximal — only_shuffled | 0.429674358 | 0.661607444 | 0.618161259 |
| AG proximal — shuffle | 0.428296542 | 0.660405967 | 0.617097029 |
| Curated repressive TF targets — drop | 0.428321742 | 0.660541884 | 0.617114163 |
| Curated repressive TF targets — only | 0.429654468 | 0.661598815 | 0.618167870 |
| Curated repressive TF targets — only_shuffled | 0.429668051 | 0.661650829 | 0.618161997 |
| Curated repressive TF targets — shuffle | 0.428307004 | 0.660527850 | 0.617105626 |
| Curated activating TF targets — drop | 0.428534077 | 0.660724984 | 0.617183709 |
| Curated activating TF targets — only | 0.429419246 | 0.661391224 | 0.618082631 |
| Curated activating TF targets — only_shuffled | 0.429457962 | 0.661519554 | 0.618075915 |
| Curated activating TF targets — shuffle | 0.428324444 | 0.660583441 | 0.617094852 |
| Curated unsigned TF targets — drop | 0.428329751 | 0.660483354 | 0.617120881 |
| Curated unsigned TF targets — only | 0.429650938 | 0.661647708 | 0.618163414 |
| Curated unsigned TF targets — only_shuffled | 0.429647013 | 0.661599822 | 0.618135718 |
| Curated unsigned TF targets — shuffle | 0.428293309 | 0.660418743 | 0.617085295 |
| eCLIP RNA binding — drop | 0.428384083 | 0.660639850 | 0.617244356 |
| eCLIP RNA binding — only | 0.429603221 | 0.661530702 | 0.618059784 |
| eCLIP RNA binding — only_shuffled | 0.429594275 | 0.661637576 | 0.618078994 |
| eCLIP RNA binding — shuffle | 0.428301147 | 0.660613786 | 0.617151755 |
| Reactome RNA products — drop | 0.428292190 | 0.660476148 | 0.617104983 |
| Reactome RNA products — only | 0.429688109 | 0.661663405 | 0.618179792 |
| Reactome RNA products — only_shuffled | 0.429685982 | 0.661666013 | 0.618170797 |
| Reactome RNA products — shuffle | 0.428291804 | 0.660476347 | 0.617104386 |
| Stress → AG distal — drop | 0.428311508 | 0.660484717 | 0.617145873 |
| Stress → AG distal — only | 0.429651088 | 0.661614516 | 0.618112808 |
| Stress → AG distal — only_shuffled | 0.429642036 | 0.661592041 | 0.618123177 |
| Stress → AG distal — shuffle | 0.428270324 | 0.660408309 | 0.617095217 |
| Stress → AG proximal — drop | 0.428291489 | 0.660480528 | 0.617111207 |
| Stress → AG proximal — only | 0.429684301 | 0.661651317 | 0.618164064 |
| Stress → AG proximal — only_shuffled | 0.429685681 | 0.661661170 | 0.618168204 |
| Stress → AG proximal — shuffle | 0.428291508 | 0.660476838 | 0.617109341 |
| Stress → repressive TF targets — drop | 0.428293861 | 0.660475141 | 0.617112598 |
| Stress → repressive TF targets — only | 0.429686315 | 0.661665338 | 0.618171253 |
| Stress → repressive TF targets — only_shuffled | 0.429686151 | 0.661665725 | 0.618170967 |
| Stress → repressive TF targets — shuffle | 0.428293703 | 0.660475095 | 0.617112212 |
| Stress → activating TF targets — drop | 0.428321939 | 0.660490800 | 0.617145833 |
| Stress → activating TF targets — only | 0.429636013 | 0.661614629 | 0.618111503 |
| Stress → activating TF targets — only_shuffled | 0.429613333 | 0.661550199 | 0.618085911 |
| Stress → activating TF targets — shuffle | 0.428253700 | 0.660377056 | 0.617060688 |
| Stress → unsigned TF targets — drop | 0.428298343 | 0.660475120 | 0.617115843 |
| Stress → unsigned TF targets — only | 0.429676760 | 0.661662658 | 0.618164249 |
| Stress → unsigned TF targets — only_shuffled | 0.429680773 | 0.661658749 | 0.618164178 |
| Stress → unsigned TF targets — shuffle | 0.428292632 | 0.660467317 | 0.617107651 |
