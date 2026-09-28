"""Export allowlisted experiment report JSON through authenticated Actions logs.

Used when workstation SSH credentials expire; excludes checkpoints, input arrays,
raw cell data, credentials and environment variables. SHA256 protects transfer.
"""
import argparse, base64, hashlib, io, json, tarfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
root=a.out
required=['results.json','model_manifest.json','preflight.json','protocol.json','input_manifest.json',
          'input_reuse.json','response_targets.json','gradient_probe.json','anchor_verification.json',
          'runner_verification.json','cloud_results.ref.json']
optional=['numerical_audit.json','recovery_provenance.json','teacher_geometry.json']
cloud=json.loads((root/'cloud_results.ref.json').read_text())
verify=json.loads((root/'runner_verification.json').read_text())
assert cloud['all_cloud_files_verified'] and verify['verified']
files=[root/n for n in required]+[root/n for n in optional if (root/n).exists()]
files+=sorted(root.glob('teachers/*/*/training.json'))+sorted(root.glob('logs/*.json'))
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w:gz') as t:
    for f in files:t.add(f,arcname=f.relative_to(root).as_posix())
raw=b.getvalue();enc=base64.b64encode(raw).decode()
print('RICO_REPORT_BEGIN',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),files=len(files))))
for start in range(0,len(enc),2048):print('RICO_REPORT_CHUNK',enc[start:start+2048])
print('RICO_REPORT_END')
