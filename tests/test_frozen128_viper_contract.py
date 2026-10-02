import hashlib
import json
import torch
import pytest
from rico.domain.frozen128_runtime import save_model, read_prepared


def test_model_export_is_byte_stable_and_restorable(tmp_path):
    payload = {'epoch': 6, 'model': {'weight': torch.arange(12).reshape(3,4).float()},
               'dependency': {'basis': torch.eye(3)}, 'seed':123460}
    a, b = tmp_path/'a.pt', tmp_path/'b.pt'
    save_model(a, payload)
    save_model(b, {'seed':payload['seed'], 'dependency':payload['dependency'],
                   'model':payload['model'], 'epoch':payload['epoch']})
    assert a.read_bytes() == b.read_bytes()
    got = torch.load(a, weights_only=True)
    torch.testing.assert_close(got['model']['weight'], payload['model']['weight'])


def test_prepared_input_tampering_fails_before_tensor_load(tmp_path):
    data = tmp_path/'runtime.pt';data.write_bytes(b'original')
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'files':{'runtime':{'sha256':hashlib.sha256(data.read_bytes()).hexdigest()}}}))
    data.write_bytes(b'changed')
    with pytest.raises(AssertionError, match='runtime'):
        read_prepared({'manifest':manifest,'runtime':data})
