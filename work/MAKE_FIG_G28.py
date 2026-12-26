"""Figure for G28 and G29: known offsets injected into the real 18V log. Usage: python3 MAKE_FIG_G28.py G28_A_results.csv G29_results.csv <out.pdf>"""
import sys, numpy as np, pandas as pd
from figstyle import *
a = pd.read_csv(sys.argv[1]); b = pd.read_csv(sys.argv[2]); key = ['kind', 'B', 'seed']
d = b.merge(a[key + ['parent_first', 'child_first', 'OTH_F1', 'OTHno_F1', 'THP_F1']], on=key, how='left', suffixes=('', '_a'))
for c in ('parent_first', 'child_first', 'OTH_F1', 'OTHno_F1', 'THP_F1'): d[c] = d[c].fillna(d[c + '_a'])
base = d[d.kind == 'none'].iloc[0]; fig, axs = plt.subplots(1, 3, figsize=(W, 2.3))
c = pd.concat([d[d.kind == 'none'], d[d.kind == 'constructed']]).sort_values('B'); xc = np.arange(len(c))
ax = axs[0]; ax.plot(xc, c.parent_first, '-o', color=BLUE); ax.plot(xc, c.child_first, '-s', color=VERM)
ax.set_ylabel('expert edges with a reliable order'); ax.set_ylim(0, 19); ax.set_yticks([0, 5, 10, 15]); ax.text(4.9, 3.0, 'parent first', color=BLUE, va='bottom', ha='center'); ax.text(0.2, 0.3, 'child first (reversed)', color=VERM, va='bottom')
panel(ax, 'a', 'Order check, constructed shift'); ax.set_xticks(xc); ax.set_xticklabels(c.B.astype(int))
S = (('THP_F1', INK, 'o', 'THP, converged'), ('PTR_F1', VERM, 'D', 'lagged correlation'), ('OTH_F1', GREEN, 's', 'OTH with offsets'), ('OTHno_F1', GREY, '^', 'OTH without offsets'))
ax = axs[1]
for col, colr, mk, lab in S: ax.plot(xc, c[col].values, '-' + mk, color=colr, label=lab, ms=3.5)
ax.set_ylim(0, 0.6); ax.set_xticks(xc); ax.set_xticklabels(c.B.astype(int)); panel(ax, 'b', 'Constructed shift'); ax.set_ylabel('F1 against the expert DAG'); ax.legend(loc='upper right', fontsize=5.5)
ax = axs[2]; r = d[d.kind == 'random']; xr = np.arange(4)
for col, colr, mk, lab in S:
    g = r.groupby('B')[col]; m = np.r_[base[col], g.mean().values]; lo = np.r_[base[col], g.min().values]; hi = np.r_[base[col], g.max().values]
    ax.fill_between(xr, lo, hi, color=colr, alpha=0.13, lw=0); ax.plot(xr, m, '-' + mk, color=colr, ms=3.5)
ax.set_ylim(0, 0.6); ax.set_xticks(xr); ax.set_xticklabels([0, 30, 120, 600]); panel(ax, 'c', 'Random offsets (5 seeds)')
for ax in axs: ax.set_xlabel('largest injected offset B (s)')
fig.savefig(sys.argv[3]); plt.close(fig)
