"""Figure 5: size selected by the largest-gap rule as a percentage of the reference size, one row per dataset.
(a) datasets on which the rule was first evaluated (G16_results.csv); (b) frozen test on held-out simulated logs (G18/G18_results.csv)."""
import numpy as np, pandas as pd
from figstyle import *
A = pd.read_csv('G16_results.csv').set_index('network'); B = pd.read_csv('G18/G18_results.csv').set_index('log')
groups_a = (('order reliable', [('CSL 1', 'CSL1'), ('CSL 2', 'CSL2'), ('CSL 3', 'CSL3'), ('CSL 5', 'CSL5')], 'o'),
            ('reversed-order edges', [('CSL 4', 'CSL4'), ('CSL 6', 'CSL6')], 'o'),
            ('Huawei: reference is the expert graph', [('18V', '18V'), ('24V', '24V'), ('25V', '25V')], 's'))
sim = lambda p: [(f'{n}, seed {s}', f'SIM_{n}_{p}_s{s}') for n in ('24V', '25V') for s in (0, 1)]
groups_b = (('generating graph perturbed', sim('p30'), 'o'), ('expert graph generates the log', sim('p00'), 'o'))
rows = lambda g: sum(len(x[1]) + 1.2 for x in g)
fig, axs = plt.subplots(1, 2, figsize=(W, 2.95), gridspec_kw=dict(width_ratios=[1, 1]))
for ax, D, groups, let, title in ((axs[0], A, groups_a, 'a', 'Benchmarks'), (axs[1], B, groups_b, 'b', 'Held-out simulated logs')):
    ymax = rows(groups_a); y = ymax; ticks, labels = [], []
    ax.axvspan(90, 110, color='#e4e8ec', lw=0, zorder=0); ax.axvline(100, color=GREY, lw=0.8, zorder=1)
    for name, items, mk in groups:
        y -= 1.25; ax.text(2, y, name, fontsize=6.3, color=MUTED, va='center', ha='left'); y += 0.05
        for lab, key in items:
            y -= 1.0; k, r = int(D.loc[key, 'k_hat']), int(D.loc[key, 'r']); x = 100 * k / r; ticks.append(y); labels.append(lab)
            ax.plot([0, x], [y, y], color=LIGHT, lw=0.8, zorder=2, solid_capstyle='butt')
            ax.plot(x, y, mk, ms=5.2 if mk == 'o' else 4.6, color=BLUE, mfc=BLUE if mk == 'o' else 'white', mec='white' if mk == 'o' else INK, mew=0.7 if mk == 'o' else 1.0, zorder=4)
            ax.text(158, y, f'{k} of {r}', fontsize=6.3, va='center', ha='right')
    ax.set_xlim(0, 160); ax.set_ylim(-0.7, ymax - 0.5); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(['0', '50%', '100%']); ax.set_yticks(ticks); ax.set_yticklabels(labels)
    ax.tick_params(axis='y', length=0); ax.grid(False); ax.spines['left'].set_visible(False); ax.set_xlabel('Edges selected, as a share of the reference size'); panel(ax, let, title)
    if let == 'a': ax.annotate('reference size \u00b110%', (100, 1), xycoords=('data', 'axes fraction'), xytext=(0, 3), textcoords='offset points', fontsize=6, color=MUTED, va='bottom', ha='center', annotation_clip=False)
save(fig, 'fig_size_rule'); print('ok')
