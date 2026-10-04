"""Confirm two fixed student seeds for the already promoted response210 teacher."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_crossfit_baseline as b
from rico.experiments.archive import direct_mil_modern_family_screen as s
from rico.experiments.archive import direct_mil_teacher_normalization_probe as n

c = b.c
MODE = 'response_complement146'

def students(args):
    b.guard()
    args.out.mkdir(parents=True, exist_ok=False)
    pin = c.panel.read_json('configs/frozen_direct_mil_teacher_response210_candidate_2026-09-27.json')
    parent = c.panel.read_json(pin['upstream_config'])
    assert pin['selected'] == MODE + ':none'
    previous = Path(args.confirm)
    keypath = previous / 'teachers' / MODE / 'keys.npz'
    assert c.base.sha(keypath) == pin['teacher']['keys_sha256']
    assert c.base.sha(keypath.parent / 'teacher.pt') == pin['teacher']['checkpoint_sha256']
    assert c.base.sha(keypath.parent / 'bags.npz') == pin['teacher']['bags_sha256']
    data = b.data()
    data['keys'] = F.normalize(torch.as_tensor(c.load(keypath)['keys'], device='cuda'), dim=1)
    data['hashes'] = {**{k: v['sha256'] for k, v in parent['inputs'].items()},
                      'probe_teacher_keys': c.base.sha(keypath),
                      'probe_bags': c.base.sha(keypath.parent / 'bags.npz')}
    truth = {split: c.load(b.ROOT / 'labels' / (split + '.npz'))['gene_delta'] for split in ('fit', 'tune')}
    s.SPECS[MODE] = {}
    rows = []
    for seed in (123461, 123462):
        model, history = s.train(data, MODE, seed, epochs=16)
        row = s.record(args, model, data, MODE, seed, truth, history)
        row.update(changed_components=['teacher.cell_information.response_complement146'],
                   teacher_checkpoint_sha256=pin['teacher']['checkpoint_sha256'],
                   teacher_keys_sha256=pin['teacher']['keys_sha256'])
        rows.append(row)
    c.write(args.out / 'tune_records.json', rows)
    canonical = pin['per_seed']['123460']['TUNE_PD']
    c.write(args.out / 'tune_freeze.json', {
        'selected': MODE, 'selection': pin['selection'],
        'configuration_preselected_before_confirmation': True,
        'mean_TUNE': {MODE: float(np.mean([canonical] + [r['tune_PD'] for r in rows])),
                      'reference': parent['metrics']['mean_TUNE']},
        'HOLD_truth_opened_for_new_arms': False,
        'prediction_hashes': {r['arm']: r['hold_prediction_sha256'] for r in rows},
    })
    c.write(args.out / 'protocol.json', {
        'source_commit': os.environ['GITHUB_SHA'], 'github_run_id': os.environ['GITHUB_RUN_ID'],
        'selected_config': pin, 'seeds': [123461, 123462], 'teacher_retrained': False,
        'student_epochs': 16, 'FIT_used_for_fitting': True, 'FIT_plus_TUNE_refit': False,
        'TUNE_used_for_fitting': False, 'HOLD_response_truth_access_before_freeze': False,
        'controls': 'All control predictions, ctrl19/control20 and gene shift frozen',
    })

def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('students', 'evaluate', 'verify'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--confirm', required=True)
    args = p.parse_args()
    {'students': students, 'evaluate': n.evaluate, 'verify': n.verify}[args.phase](args)

if __name__ == '__main__':
    main()
