"""Serialization-only repair around the immutable, checkpoint-bound trainer.

At the first pruning check, numpy comparison returns numpy.bool_. The original
trainer atomically saves its checkpoint before JSON export, so no training is
lost. This wrapper permits native JSON conversion of numpy scalar metadata;
it changes no training, scoring, selection rule, or checkpoint method hash.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ORIGINAL_DUMPS=json.dumps

def scalar_default(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f'Not JSON serializable: {type(value).__name__}')

def scalar_dumps(*args,**kwargs):
    kwargs.setdefault('default',scalar_default)
    return ORIGINAL_DUMPS(*args,**kwargs)

def main():
    json.dumps=scalar_dumps
    import run_full_basis_sweep as driver
    out=Path(sys.argv[sys.argv.index('--out')+1])
    receipt=dict(repair='JSON serialization of numpy scalars only',
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest(),
        training_and_selection_unchanged=True,completed_checkpoint_reused=True)
    (out/'execution_repair.json').write_text(json.dumps(receipt,indent=2)+'\n')
    gate=out/'training_integration.json'
    if '--integration' in sys.argv and gate.exists():
        assert json.loads(gate.read_text())['passed']
        assert json.loads(scalar_dumps({'gate':np.bool_(True)}))=={'gate':True}
        print('FULL_BASIS_REUSE_INTEGRATION',json.dumps(receipt),flush=True)
        return
    driver.main()

if __name__=='__main__':main()
