"""Figures 2-4 of the paper, computed only from saved result files (ITER_CURVE_18V.csv, PKG10_EDGE_LEVEL.csv, G8c_results.csv)."""
import numpy as np, pandas as pd
from scipy.stats import binomtest
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from figstyle import *

# ---- Figure 2: THP search path on 18V and the truncation ceiling ------------------------------------------------
I = pd.read_csv('ITER_CURVE_18V.csv'); I = I[I.penalty == 'BIC']; r = 69; cap = 20
m = np.arange(0, I.iteration.max() + 1); ceil = 2 * np.minimum(m, r) / (np.minimum(m, r) + r)
f20 = float(I[I.iteration == cap].F1.iloc[0]); fend = float(I.F1.iloc[-1]); last = int(I.iteration.iloc[-1])
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.1), )
for ax in (a, b):
    ax.axvspan(cap, last + 1, color='#eef2f5', lw=0, zorder=0); ax.axvline(cap, color=VERM, lw=0.9, zorder=2)
    ax.set_xlim(0, last + 1); ax.set_xlabel('Search iteration'); ax.set_xticks([0, 10, 20, 30, 40, 50])
a.plot(m, ceil, color=GREY, lw=1.0, ls=(0, (4, 2)), zorder=3); a.plot(I.iteration, I.F1, color=BLUE, zorder=4)
a.plot([cap], [f20], 'o', color=VERM, mec='white', mew=0.8, ms=5, zorder=5); a.plot([last], [fend], 'o', color=BLUE, mec='white', mew=0.8, ms=5, zorder=5)
a.text(cap + 1.5, f20 - 0.03, f'stops here by default\nF1 = {f20:.3f}', fontsize=6.5, va='top', ha='left')
a.annotate(f'run to the end\nF1 = {fend:.3f}', (last, fend), xytext=(6, 0), textcoords='offset points', fontsize=6.5, va='center', ha='left', annotation_clip=False)
a.annotate('highest F1\npossible', (last, ceil[-1]), xytext=(6, 0), textcoords='offset points', color=MUTED, fontsize=6.5, va='center', ha='left', annotation_clip=False)
for ax in (a, b): ax.text(cap + 1.2, 0.975, 'after the default cap of 20', transform=ax.get_xaxis_transform(), fontsize=6, color=MUTED, va='top')
a.set_ylim(0, 1); a.set_ylabel('F1 against the expert graph'); panel(a, 'a', 'F1 keeps rising after the default cap')
b.plot(I.iteration, I.TP, color=BLUE, zorder=4); b.plot(I.iteration, I.FP, color=VERM, zorder=4); b.axhline(r, color=GREY, lw=1.0, ls=(0, (4, 2)), zorder=3)
b.annotate(f'{r} edges in the\nexpert graph', (last, r), xytext=(6, 0), textcoords='offset points', color=MUTED, fontsize=6.5, va='center', ha='left', annotation_clip=False)
b.plot([last], [I.TP.iloc[-1]], 'o', color=BLUE, mec='white', mew=0.8, ms=5, zorder=5, clip_on=False); b.plot([last], [I.FP.iloc[-1]], 'o', color=VERM, mec='white', mew=0.8, ms=5, zorder=5, clip_on=False)
b.annotate(f'{int(I.TP.iloc[-1])} in the\nexpert graph', (last, I.TP.iloc[-1]), xytext=(6, 0), textcoords='offset points', fontsize=6.5, va='center', ha='left', annotation_clip=False)
b.annotate(f'{int(I.FP.iloc[-1])} not in the\nexpert graph', (last, I.FP.iloc[-1]), xytext=(6, 0), textcoords='offset points', fontsize=6.5, va='center', ha='left', annotation_clip=False)
b.set_ylim(0, 80); b.set_ylabel('Edges in the learned graph'); panel(b, 'b', 'Edges of the learned graph')
save(fig, 'fig_thp_curve')

# ---- Figure 3: per-edge parent-first share (three stacked panels, shared legend) --------------------------------
P = pd.read_csv('PKG10_EDGE_LEVEL.csv'); P = P[P.n_untied >= 20].copy()
P['p'] = [binomtest(int(round(f * n)), int(n), 0.5).pvalue for f, n in zip(P.forward_share, P.n_untied)]
nets = [('18V_55N_Wireless', '18V wireless'), ('24V_439N_Microwave', '24V microwave'), ('25V_474N_Microwave', '25V microwave')]
fig, axs = plt.subplots(3, 1, figsize=(W, 3.75), sharex=True, sharey=True); bins = np.linspace(0, 1, 21)
for ax, (n, lab), let in zip(axs, nets, 'abc'):
    s = P[P.network == n]; sf = s[(s.p < 0.01) & (s.forward_share > 0.5)]; sr = s[(s.p < 0.01) & (s.forward_share < 0.5)]; ns = s[s.p >= 0.01]
    ax.hist([sr.forward_share, ns.forward_share, sf.forward_share], bins=bins, stacked=True, color=[VERM, LIGHT, BLUE], edgecolor='white', linewidth=0.5)
    ax.axvline(0.5, color=INK, lw=0.7, ls=(0, (3, 2))); ax.grid(axis='x', visible=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 13.5); ax.set_yticks([0, 5, 10])
    ax.text(0.012, 0.95, f'({let})', transform=ax.transAxes, fontweight='bold', fontsize=7.5, va='top'); ax.text(0.05, 0.95, f'{lab} ({len(s)} testable edges)', transform=ax.transAxes, fontsize=7, va='top')
    ax.text(0.988, 0.95, f'{len(sr)} child first     {len(ns)} no reliable order     {len(sf)} parent first', transform=ax.transAxes, fontsize=6.3, color=MUTED, va='top', ha='right')
axs[-1].set_xticks([0, 0.25, 0.5, 0.75, 1]); axs[-1].set_xticklabels(['0', '0.25', '0.5', '0.75', '1']); axs[1].set_ylabel('Number of expert edges')
axs[-1].set_xlabel('How often the parent alarm type is logged before its child (share of co-occurrences)')
axs[0].annotate('no preference', (0.5, 13.5), xytext=(3, -17), textcoords='offset points', fontsize=6, color=MUTED, va='top', ha='left')
for xx, t, ha in ((0.0, 'child always first', 'left'), (1.0, 'parent always first', 'right')): axs[-1].annotate(t, (xx, 0), xycoords=('data', 'axes fraction'), xytext=(0, -13), textcoords='offset points', fontsize=6, color=MUTED, va='top', ha=ha, annotation_clip=False)
fig.legend(handles=[Patch(fc=VERM, label='Child type logged first'), Patch(fc=LIGHT, label='No reliable order'), Patch(fc=BLUE, label='Parent type logged first')], loc='outside upper center', ncol=3, columnspacing=2.2, handlelength=1.4, handleheight=0.8)
save(fig, 'fig_forward_share')

# ---- Figure 4: reference ceiling in model-matched simulation (G8c, no repeated alarms) -------------------------
G = pd.read_csv('G8c_results.csv'); G = G[~G.repeats]; real = {'24V_439N_Microwave': (0.212, 0.365), '25V_474N_Microwave': (0.277, 0.311)}   # real-data F1 at k = r of OTH, SHP, NPHC (AUDIT_EXTRA.md)
series = (('F1_vs_Dg', BLUE, '-', 'o', 'Estimator against the generating graph'), ('F1_at_kE', GREEN, '-', 's', 'Estimator against the expert graph'), ('overlap_Dg_D', INK, (0, (3, 2)), 'D', 'Overlap of the two graphs'))
fig, axs = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
for ax, n, let in zip(axs, real, 'ab'):
    g = G[G.network == n].groupby('p')[[c[0] for c in series]].agg(['mean', 'min', 'max']); x = g.index.values
    ax.axhspan(*real[n], color=VERM, alpha=0.16, lw=0, zorder=1)
    for col, c, ls, mk, lab in series:
        hollow = col == 'overlap_Dg_D'
        ax.fill_between(x, g[(col, 'min')], g[(col, 'max')], color=c, alpha=0.15, lw=0, zorder=2)
        ax.plot(x, g[(col, 'mean')], color=c, ls=ls, lw=1.0 if hollow else 1.4, marker=mk, ms=4.2 if hollow else 4.5, mfc='white' if hollow else c, mec=c if hollow else 'white', mew=0.8 if hollow else 0.7, zorder=4 if hollow else 3)
    ax.set_xticks(x); ax.set_xticklabels([f'{v:.0%}' for v in x]); ax.set_xlim(x[0] - 0.03, x[-1] + 0.03); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.grid(axis='x', visible=False)
    panel(ax, let, n.split('_')[0] + ' microwave')
axs[0].set_ylabel('F1 score'); fig.supxlabel('Share of expert edges reversed, and share replaced, in the generating graph', fontsize=7)
a0 = axs[0]; kw = dict(fontsize=6.5, va='center', ha='left')
a0.text(0.158, 0.915, 'scored against the generating graph: almost perfect', color=INK, **kw)
a0.annotate('scored against the expert graph:\nequal to the overlap of the two graphs (diamonds)', (0.262, 0.47), xytext=(0.285, 0.64), fontsize=6.5, va='center', ha='left', arrowprops=dict(arrowstyle='-', lw=0.5, color=MUTED, shrinkA=1, shrinkB=2))
a0.text(0.158, 0.285, 'F1 on the real logs', color=INK, **kw)
save(fig, 'fig_reference_ceiling'); print('ok')
