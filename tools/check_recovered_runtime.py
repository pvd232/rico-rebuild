"""Fresh-process check of the preferred clean-model factory; no training."""
from pathlib import Path
import json
import numpy as np
from rico.domain.asymmetric_hopfield import load_clean_asymmetric, file_sha

root=Path('/home/machina/rico-controlstate-stopping-experiment')
capsule=root/'frozen_asymmetric_recovered/36151196787'
with np.load(capsule/'queries.npz') as q:
    for seed in (123457,123458,123459):
        model=load_clean_asymmetric(capsule,seed=seed,device='cuda')
        assert type(model).__name__=='CalibratedAsymmetricHopfield'
        with np.load(capsule/f'predictions_{seed}.npz') as saved:
            for split in ('tune','hold'):
                np.testing.assert_array_equal(model.predict(q['family_'+split],q['control_'+split]),saved[split])
for bad in (root/'frozen_asymmetric_winner/36147245854',root/'frozen_asymmetric_clean/36138438188'):
    try:load_clean_asymmetric(bad,device='cuda')
    except ValueError:pass
    else:raise AssertionError('Rejected source unexpectedly admitted')
print(json.dumps({'status':'PASSED','preferred_factory_six_predictions_exact':True,
 'legacy_and_wrong_key_rejected':True,'frozen_sha256':file_sha(capsule/'frozen.json')},sort_keys=True))
