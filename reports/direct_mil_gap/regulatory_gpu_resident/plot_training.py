"""Plot archived, already-weighted FIT losses; no missing split curves invented."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).parent
colors = {1: '#2563eb', 0: '#e07a24'}
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
for weight in (1, 0):
    history = json.loads((root / f'history_distill_{weight}.json').read_text())
    for ax, (key, title) in zip(axes.flat, [
        ('coefficient', 'Coefficient MSE (weighted)'),
        ('gene_correlation', 'Gene Pearson loss (weighted)'),
        ('reconstruction', 'Full-FIT reconstruction loss (weighted)'),
        ('alignment', 'Teacher cosine alignment loss (weighted)'),
    ]):
        ax.plot([h['epoch'] for h in history], [h['losses'][key] for h in history],
                color=colors[weight], linewidth=2.4, label=f'Distillation {"on" if weight else "off"}')
        ax.axvline(8.5, color='#94a3b8', linestyle=':', linewidth=1)
        ax.set(title=title, xlabel='Epoch', xticks=[1, 4, 8, 12, 16], xlim=(1, 16))
        ax.grid(alpha=.16)
        ax.spines[['top', 'right']].set_visible(False)
axes[0, 0].legend(frameon=False)
fig.suptitle('Completed regulatory runs: smooth FIT optimization, divergent final split scores', fontsize=14)
fig.supxlabel('Dotted line: learning rate 0.001 → 0.0003. TUNE/HOLD were scored only after epoch 16.', fontsize=10)
fig.savefig(root / 'training_curves.png', dpi=170, facecolor='white')
fig.savefig(root / 'training_curves.pdf', facecolor='white')
