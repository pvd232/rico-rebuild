"""Make continuation diagnostics from sealed, already-scored experiment records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(root):
    results = json.loads((root / 'results.json').read_text())
    starts = {row['arm']: row for row in results['start_rows']}
    histories = {row['arm']: json.loads((root / row['arm'] / 'training.json').read_text())['history']
                 for row in results['rows']}
    colors = {'annealed': '#cf602c', 'frozen': '#2172a6'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .17, 'figure.dpi': 150})
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharey='row')
    diagnostics, da = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True)
    analysis = []
    for column, (k, rank) in enumerate(results['protocol']['pairs']):
        base = f'B{k}_S{rank}'
        prefix = histories[base + '_annealed'][:16]
        epochs = [h['epoch'] for h in prefix]
        axes[0, column].plot(epochs, [h['scores']['tune_PD'] for h in prefix],
                             color='#666666', label='Original training', lw=1.8)
        full = [h for h in prefix if h['epoch'] % 4 == 0]
        axes[2, column].plot([h['epoch'] for h in full], [h['scores']['fit_PD'] for h in full],
                             color='#666666', marker='o', markersize=3, lw=1.8)
        axes[0, column].axhline(starts[base]['parent_best']['TUNE'], color='#888888',
                                ls=':', lw=1.2, label='Earlier best (pass 5)')
        for mode in ('annealed', 'frozen'):
            name = base + '_' + mode
            history = histories[name]
            tail = history[16:]
            joined = history[15:]
            x = [h['epoch'] for h in joined]
            axes[0, column].plot(x, [h['scores']['tune_PD'] for h in joined],
                                 color=colors[mode], label=mode.capitalize(), lw=2)
            axes[1, column].plot(x, [h['scores']['tune_PD'] for h in joined],
                                 color=colors[mode], label=mode.capitalize(), lw=2, marker='o', markersize=3)
            full = [h for h in joined if h['epoch'] % 4 == 0]
            axes[2, column].plot([h['epoch'] for h in full], [h['scores']['fit_PD'] for h in full],
                                 color=colors[mode], marker='o', markersize=3, lw=2)
            if mode == 'annealed':
                da[0, column].plot([h['epoch'] for h in tail],
                    [h['basis_movement']['subspace_rms_sine'] for h in tail],
                    color=colors[mode], marker='o', markersize=3)
                da[1, column].plot([h['epoch'] for h in tail],
                    [h['projected_gradient_rms'] for h in tail],
                    color=colors[mode], marker='o', markersize=3)
            first, last = tail[0], tail[-1]
            summary = dict(arm=name, TUNE16=history[15]['scores']['tune_PD'],
                TUNE32=last['scores']['tune_PD'], FIT16=history[15]['scores']['fit_PD'],
                FIT32=last['scores']['fit_PD'],
                FIT_MSE16=history[15]['scores']['fit_MSE'], FIT_MSE32=last['scores']['fit_MSE'],
                TUNE_change16_to32=last['scores']['tune_PD'] - history[15]['scores']['tune_PD'],
                FIT_change16_to32=last['scores']['fit_PD'] - history[15]['scores']['fit_PD'],
                last4_TUNE_slope_per_pass=float(np.polyfit([h['epoch'] for h in tail[-4:]],
                    [h['scores']['tune_PD'] for h in tail[-4:]], 1)[0]),
                loss17=sum(first['losses'].values()), loss32=sum(last['losses'].values()),
                loss_components17=first['losses'], loss_components32=last['losses'],
                projected_gradient_rms17=first['projected_gradient_rms'],
                projected_gradient_rms32=last['projected_gradient_rms'],
                subspace_step17=first['basis_movement']['subspace_rms_sine'],
                subspace_step32=last['basis_movement']['subspace_rms_sine'],
                movement16_to32=last['movement_from_pass16'],
                teacher_keys_relative_change32=last['teacher_keys_relative_change'],
                teacher_keys_mean_relative_change_last4=float(np.mean([h['teacher_keys_relative_change'] for h in tail[-4:]])),
                family_relative_change32=last['family_relative_change'],
                control_family_relative_change32=last['control_family_relative_change'],
                prediction_training_seconds=sum(h['training_seconds'] for h in tail),
                pass_seconds=sum(h['pass_seconds'] for h in tail),
                frozen_basis_exact=all(h['basis_movement']['coordinate_relative_step'] == 0 for h in tail)
                    if mode == 'frozen' else None)
            analysis.append(summary)
        axes[0, column].set_title(f'Full basis {k} / activity rank {rank}', fontweight='bold')
        da[0, column].set_title(f'Full basis {k} / activity rank {rank}', fontweight='bold')
        for row in (0, 2):
            axes[row, column].axvline(16, color='#777777', ls='--', lw=1)
            axes[row, column].axvspan(16, 32, color='#aaa', alpha=.055)
            axes[row, column].set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
            axes[row, column].set_xlim(1, 32)
        for row in range(2):
            da[row, column].set_xticks([17, 20, 24, 28, 32])
            da[row, column].set_xlim(17, 32)
        axes[1, column].set_xticks([16, 20, 24, 28, 32])
        axes[1, column].set_xlim(16, 32)
        axes[1, column].set_title('Continuation interval, expanded scale', fontsize=10)
        axes[2, column].set_xlabel('Full-FIT training pass')
        da[1, column].set_xlabel('Continuation pass')
        axes[0, column].legend(loc='lower left', fontsize=8, frameon=False)
    axes[0, 0].set_ylabel('TUNE mean Pearson correlation')
    axes[1, 0].set_ylabel('TUNE mean Pearson correlation')
    axes[2, 0].set_ylabel('Full-FIT mean Pearson correlation')
    da[0, 0].set_ylabel('Basis subspace step (RMS sine)')
    da[1, 0].set_ylabel('Projected minibatch gradient RMS')
    gradient_limit = 1.12 * max(h['projected_gradient_rms'] for history in histories.values()
                               for h in history[16:] if h['projected_gradient_rms'] is not None)
    for axis in da[0]:
        axis.set_ylim(bottom=0)
    for axis in da[1]:
        axis.set_ylim(0, gradient_limit)
    fig.suptitle('Annealing versus freezing from the same pass-16 checkpoint', fontsize=14, fontweight='bold')
    fig.text(.5, .016, 'Full-FIT evaluated every four passes. Checkpoint selection uses TUNE; HOLD is scored separately.',
             ha='center', fontsize=9, color='#555555')
    diagnostics.suptitle('Basis movement and gradients during annealing', fontsize=14, fontweight='bold')
    diagnostics.text(.5, .016,
        'Cosine basis LR: 1e-5 at pass 17 to 1e-6 at pass 32. Frozen controls have exactly zero movement.',
        ha='center', fontsize=9, color='#555555')
    for figure, stem in ((fig, 'learning_curves'), (diagnostics, 'basis_diagnostics')):
        figure.tight_layout(rect=[0, .045, 1, .955])
        figure.savefig(root / (stem + '.png'))
        figure.savefig(root / (stem + '.svg'))
        plt.close(figure)
    (root / 'analysis.json').write_text(json.dumps({'rows': analysis,
        'total_added_passes': 64, 'notes': 'Gradients are stochastic norms, not a stationarity test. FIT uses only full-FIT evaluations.'}, indent=2) + '\n')
    print(json.dumps(analysis, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
