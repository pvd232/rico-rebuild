# Fresh response curriculum and metric capacity

The preceding fully joint fresh screen reached HOLD0.572124 at step20, then
overfit while FIT reconstruction improved. This follow-up tests a staged
response-learning curriculum and a metric capacity constraint. It uses no old
predictor checkpoint or targets. Only the verified fixed data/preprocessing
files from run36367378440 are reused.

1. Construct a fresh F+C FiLM teacher and train40 minibatch epochs with the
   original direct reconstruction and raw-key leave-one-out response retrieval
   objective. Select its epoch using FIT leave-one-out coefficient correlation.
   This teacher is trained from observed cells inside the current run.
2. Construct a fresh GraphStudent and metric. Train32 minibatch epochs with raw
   coefficient MSE,0.2 correlation loss, cosine alignment to this run's teacher,
   and a neutral metric geometry regularizer. The fresh teacher is frozen here.
3. Unfreeze the teacher for64 full-FIT joint steps using the exact current-bank
   gradient recomputation already verified. Teacher and student retrieval now
   use the same learned metric, and student response loss reaches the teacher.

The GraphStudent uses its canonical fresh initializer: identity message matrix,
zero graph/text additions, fresh MLP. Those are architectural initial values,
not trained parameters copied from another predictor. Teacher initialization
uses seed123460 and the original FiLM constructor. All model states are saved
before training and replayed from their constructors during verification.

The shared metric begins with equal response/family geometry and temperature0.1.
There is no previous5/4 weighting. The four architectures are:

| Metric | Learned geometry |
|---|---|
| block | One learned Family64/response128 relative scale |
| diagonal |192 independent positive coordinate scales |
| lowrank | Positive diagonal plus rank8 residual |
| full | Unrestricted192x192 matrix |

Each uses0.1 times the mean squared departure of its Gram matrix from identity:
||W^T W-I||F^2/192. This regularizes toward neutral geometry, not a previous model.
Temperature is learned. The same shared embedding/retrieval function serves
student training and inference; there is no extra fixed Family64 logit.

Teacher pretraining uses AdamW LR0.001 and weight decay1e-4. Student/scorer LRs
are0.001 for16 epochs,0.0003 for8, then0.0001 for8. Joint LRs are teacher/student
0.0001 and metric0.0003. Scorer weight decay is0; gradient clip5 throughout.
Joint optimization restarts AdamW but continues only weights learned from
responses in this same run. No KL or synthetic targets from an old model occur.

Preflight requires identical initial prediction functions across the four
metrics, and checks every joint parameter gradient against full backpropagation.
Replay every saved checkpoint and its teacher keys in a new process, then verify
all ViperCloud artifacts. Report staged and jointly updated checkpoints distinctly.
HOLD is an adaptively used development metric; TUNE is reported. Single models
only, original data/readout and authoritative frozen pointer unchanged.
