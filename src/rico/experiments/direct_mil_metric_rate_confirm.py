"""Third-teacher confirmation of the slower learned-matrix rate."""
from pathlib import Path
import argparse,json,shutil
from rico.experiments import direct_mil_metric_tuning as screen

CODE=['src/rico/experiments/direct_mil_metric_rate_confirm.py',
      'reports/direct_mil_metric_rate_confirm_protocol_2026-09-28.md']


def configure():
    screen.TEACHERS=(123462,)
    screen.SETTINGS={name:screen.SETTINGS[name] for name in ('reference','matrix_lr003')}
    screen.CODE=list(dict.fromkeys(screen.CODE+CODE))


def run(out):
    screen.run(out,historical_reference=False)
    # Third-teacher response geometry already has a prior receipt. Compare hashes
    # only after training; no historical state or key is consumed as supervision.
    old=json.loads(Path('reports/donor_confirm_20260928/model_manifest.json').read_text())
    name='teachers/d128/123462/keys.npy';digest=screen.sha(out/name)
    assert digest==old['files_sha256'][name]
    audit=json.loads((out/'anchor_verification.json').read_text())
    audit.update(third_teacher_key_hash_matches_prior=True,teacher_keys_sha256=digest,
        reference='Fresh combined recipe at teacher123462; no historical combined-score parity claimed')
    screen.write(out/'anchor_verification.json',audit)
    protocol=json.loads((out/'protocol.json').read_text())
    protocol.update(purpose='Third-teacher confirmation of matrix LR ratio0.03 versus0.1',
        selection_source='Initial metric screen: mean HOLD gain0.000442765556166 across four pairs; all four positive',
        initial_training_run='36483787217',screen_recovery_run='36485176161',
        confirmation_success='Both new student-seed HOLD differences positive; pool all six paired outcomes, report TUNE and every endpoint',
        best_epoch_selection=False,old_predictor_supervision=False)
    screen.write(out/'protocol.json',protocol)
    manifest=json.loads((out/'model_manifest.json').read_text());manifest['files_sha256']={str(p.relative_to(out)):screen.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='model_manifest.json'}
    screen.write(out/'model_manifest.json',manifest)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','verify'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();configure()
    if a.command=='run':run(a.out)
    else:screen.verify(a.out)

if __name__=='__main__':main()
