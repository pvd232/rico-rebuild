# Frozen teacher, continued student protocol

Resume all six coordinate1 and six matched control checkpoints at student16, from verified fresh response-supervised runs36394624253 and36395019174. This is continuation of those models, not a new initialization or imitation of an older predictor.

Freeze teacher epoch15 and its keys. Restore student/metric/temperature and all AdamW moments. Recreate the fixed student shuffle generator after exactly16 permutations. Train student epochs17–32 at learning rate0.0001, metric/temperature0.00001; retain the existing measured FIT response, same-teacher cosine alignment and metric regularization losses. No joint updates, no ensembles, no old-predictor targets.

Primary endpoint32; secondary24. Save16/20/24/28/32 for every arm. Report all HOLD and TUNE scores and matched changes. No epoch selection. HOLD has been used for adaptive development.

Before each arm proceeds, require exact epoch16 score reproduction and exact restored optimizer state. During training require teacher parameters and keys unchanged. Replay all60 checkpoints in a fresh process and verify every artifact in cloud storage. The frozen go-forward pointer remains unchanged.
