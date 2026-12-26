"""Three-layer summary (graph recovery / structural-root evaluation / temporal reliability) built ONLY from saved results.
No value is typed in by hand. Missing results are shown as 'not available', never filled.
Inputs (in this folder):
  thp_log_*.json, thp_graph_*.npy  (Layer 1)  | E1c_<dataset>_gap<g>.csv (Layer 2)
  E1_edge_order_<dataset>.csv, E1_edge_order_summary_<dataset>.csv, E1_edge_order_jitter_<dataset>.csv (Layer 3)
Outputs: SUMMARY_LAYERS.md, fig1_thp_sensitivity.png/.pdf, fig2_temporal_reliability.png/.pdf, fig3_metric_divergence.png/.pdf
Usage: python3 SUMMARY_LAYERS.py <folder with the three DAG.npy files, e.g. data>"""
import sys, os, glob, json, numpy as np, pandas as pd, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from alarm_index import mapping_record
matplotlib.use('Agg'); import matplotlib.pyplot as plt
DATA = sys.argv[1]
DS = {'18V_55N_Wireless': '18V wireless', '24V_439N_Microwave': '24V microwave', '25V_474N_Microwave': '25V microwave'}
COL = {'18V_55N_Wireless': '#2a78d6', '24V_439N_Microwave': '#eb6834', '25V_474N_Microwave': '#1baf7a'}   # validated categorical slots 1-3
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
PUBLISHED = {'18V_55N_Wireless': 0.5765, '24V_439N_Microwave': 0.3719, '25V_474N_Microwave': 0.3387}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'savefig.facecolor': SURF, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6})
def dag(name):
    return np.load(os.path.join(DATA, name, name, 'DAG.npy')).astype(bool)
def shd(L, G):
    """directed SHD: missing + extra edges, a reversed edge counted once"""
    L = L.copy(); np.fill_diagonal(L, False); G = G.copy(); np.fill_diagonal(G, False)
    rev = (L & ~G & G.T)
    return int((G & ~L & ~L.T).sum() + (L & ~G & ~G.T).sum() + rev.sum())
def _shd_selftest():
    G = np.zeros((4, 4), bool); G[0, 1] = G[1, 2] = G[2, 3] = True
    L = np.zeros((4, 4), bool); L[0, 1] = True; L[2, 1] = True; L[0, 3] = True; L[3, 3] = True   # 1 correct, 1 reversed, 1 extra, 1 missing (2->3), self-loop ignored
    assert shd(L, G) == 3, shd(L, G)
_shd_selftest()
out = ["# Three-layer summary", "", "Built only from saved result files. 'n/a' means the result does not exist yet; nothing is filled in by hand.", ""]
# ---------------- Layer 1: graph recovery ----------------
# Sources are explicit (not a filename glob): G1b grid = grid_18V.jsonl (+ capped graphs), G1c = G1c_*.json (+ converged graphs),
# holdout capped = thp_log_*_holdout_CAPPED20.json.bak (+ thp_graph_*_holdout_CAPPED20.npy), holdout converged = G1c_holdout_*.json.
def graph_row(r, gpath, label):
    G0 = dag(r['dataset']); L = np.load(gpath).astype(bool) if os.path.exists(gpath) else None
    if L is not None: assert L.shape == G0.shape, f"alarm-type index mismatch in {gpath}"
    ids = pd.read_csv(os.path.join(DATA, r['dataset'], r['dataset'], 'Alarm.csv'), usecols=['alarm_id']).alarm_id.values
    MAP = mapping_record(ids, G0.shape)                                   # raises if any ID falls outside 0..K-1
    if L is not None:
        Lc = L.copy(); np.fill_diagonal(Lc, False); tp = int((Lc & G0).sum())
        assert tp == r['tp'] and int(Lc.sum()) == r['edges'], f"saved graph {gpath} does not reproduce the logged TP/edges"
    if 'index_map_sha256' in r: assert r['index_map_sha256'] == MAP['canonical_sha256'], f'mapping mismatch for {gpath}'
    return dict(run=label, dataset=r['dataset'], mode=r['mode'], penalty=r['penalty'], delta=r['delta'], max_iter=r['max_iter'],
                converged=r.get('converged', 'False (stopped at cap; checkpoint next_iter=20, done=False)' if r['max_iter'] == 20 else 'not logged'), iterations=r.get('iterations_run', r['max_iter']), n_alarms=r['n_alarms'],
                edges=r['edges'], tp=r['tp'], precision=r['precision'], recall=r['recall'], f1=r['f1'],
                reversed=int((L & ~G0 & G0.T).sum()) if L is not None else np.nan, shd=shd(L, G0) if L is not None else np.nan,
                seconds=r['seconds'], index_map_sha256=MAP['canonical_sha256'][:12], graph_file=os.path.basename(gpath) if L is not None else 'missing')
rows = []
if os.path.exists('grid_18V.jsonl'):
    for line in open('grid_18V.jsonl'):
        r = json.loads(line); suf = '' if r['penalty'] == 'BIC' else '_AIC'
        base = f"thp_graph_{r['dataset']}_full_hop{r['max_hop']}_delta{r['delta']:g}{suf}"
        g = f"{base}_iter19.npy" if os.path.exists(f"{base}_iter19.npy") else f"{base}.npy"   # graph after 20 iterations
        rows.append(graph_row(r, g, 'G1b grid (max_iter 20, capped)'))
for f in sorted(glob.glob('G1c_full_*.json')):
    r = json.load(open(f)); suf = '' if r['penalty'] == 'BIC' else '_AIC'
    rows.append(graph_row(r, f"thp_graph_{r['dataset']}_full_hop{r['max_hop']}_delta{r['delta']:g}{suf}.npy", 'G1c extended (max_iter 300)'))
for f, g, lab in (('thp_log_18V_55N_Wireless_holdout_CAPPED20.json.bak', 'thp_graph_18V_55N_Wireless_holdout_CAPPED20.npy', 'holdout, capped at 20'),
                  ('G1c_holdout_BIC_d0.1.json', 'conv/thp_holdout_converged.npy', 'holdout, converged (G1c)')):
    if os.path.exists(f): rows.append(graph_row(json.load(open(f)), g, lab))
L1 = pd.DataFrame(rows)
out += ["## Layer 1: graph recovery (THP/TTPM, gcastle 1.0.4; directed edges, self-loops removed, expert DAG)", "",
        "Every row is recomputed from its saved graph file; the script stops if TP or the edge count differ from the run log, or if the alarm-ID mapping differs.", ""]
COLS = ['run', 'penalty', 'delta', 'max_iter', 'converged', 'iterations', 'edges', 'tp', 'precision', 'recall', 'f1', 'reversed', 'shd', 'seconds', 'index_map_sha256']
for mode, title in (('full', 'Full-data runs: benchmark-conditional analysis. The published F1 0.5765 is a reference only. Any best cell or best iteration is selected with the expert DAG and is NOT a test F1. No full-data graph is used in Layer 2.'),
                    ('holdout', 'Holdout runs (learned on training days only; the pre-registered BIC/delta 0.1 graph is used in Layer 2)')):
    sub = L1[L1['mode'] == mode] if len(L1) else L1
    out += [f"### {title}", "", sub[COLS].to_markdown(index=False) if len(sub) else "n/a", ""]
for ds in DS:
    if not len(L1) or not ((L1['dataset'] == ds) & (L1['mode'] == 'full')).any(): out += [f"- {DS[ds]}: no full-data run yet (n/a)."]
if os.path.exists('ITER_CURVE_18V.md'): out += ["", "Iteration path (18V, full, delta 0.1): see ITER_CURVE_18V.md and fig4_iteration_curve.png.", ""]
out += [""]
# Figure 1: sensitivity heatmap for 18V full grid
g18 = L1[(L1['mode'] == 'full') & (L1.dataset == '18V_55N_Wireless') & (L1.run.str.startswith('G1b'))] if len(L1) else L1
if len(g18):
    P = g18.pivot_table(index='penalty', columns='delta', values='f1')
    fig, ax = plt.subplots(figsize=(4.6, 2.4)); ax.grid(False)
    im = ax.imshow(P.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#cde2fb', '#2a78d6', '#0d366b']), vmin=0, vmax=0.6, aspect='auto')
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, 'n/a' if np.isnan(v) else f"{v:.3f}", ha='center', va='center', color=INK if (np.isnan(v) or v < 0.25) else SURF, fontsize=9)
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels([f"{c:g}" for c in P.columns]); ax.set_yticks(range(P.shape[0])); ax.set_yticklabels(P.index)
    ax.set_xlabel('delta (decay)'); ax.set_ylabel('penalty')
    ax.set_title('THP graph F1 on 18V wireless, pre-registered grid (full data, max_iter 20)\nevery cell stopped at the cap (not converged); published reference 0.5765', fontsize=8, color=INK, loc='left')
    cb = fig.colorbar(im, ax=ax, fraction=0.05); cb.set_label('F1'); cb.outline.set_visible(False)
    fig.tight_layout(); [fig.savefig(f'fig1_thp_sensitivity.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
# ---------------- Layer 2: structural-root evaluation ----------------
out += ["## Layer 2: structural-root evaluation (frozen E1 manifests; label Y = f_G(S))", ""]
L2 = {}
for ds in DS:
    f = sorted(glob.glob(f'E1c_{ds}_gap*.csv'))
    if not f: out += [f"### {DS[ds]}: n/a", ""]; continue
    t = pd.read_csv(f[0], index_col=0)
    fc = glob.glob(f'conv/E1c_{ds}_gap*.csv')
    if fc:
        tc = pd.read_csv(fc[0], index_col=0)
        t = t.rename(index={'THP graph root, then earliest': 'THP graph root (holdout, capped at 20)'})
        t.loc['THP graph root (holdout, converged)'] = tc.loc['THP graph root, then earliest']
        for m in t.index:
            if m in tc.index and not m.startswith('THP'): assert np.allclose(t.loc[m].values, tc.loc[m].values), f'{m} differs between E1 runs'
    L2[ds] = t
    out += [f"### {DS[ds]} ({os.path.basename(f[0])})", "", t.round(3).to_markdown(), ""]
# ---------------- Layer 3: temporal reliability ----------------
out += ["## Layer 3: temporal reliability (training episodes, first-appearance pairing)", "",
        "Dependence: each episode contributes at most one observation per expert edge. Intervals are block-bootstrap intervals that resample whole calendar-day (18V) or hour (24V/25V) blocks of episodes, so observations from the same episode, and from edges sharing alarm types inside that episode, are always resampled together. The permutation null shuffles first-appearance times within each episode. Edge-level values are shown individually and are not treated as independent replicates of one process.", ""]
L3s, L3e = {}, {}
for ds in DS:
    fs, fe = f'E1_edge_order_summary_{ds}.csv', f'E1_edge_order_{ds}.csv'
    if not (os.path.exists(fs) and os.path.exists(fe)): out += [f"### {DS[ds]}: n/a", ""]; continue
    s = pd.read_csv(fs); e = pd.read_csv(fe); L3s[ds], L3e[ds] = s, e
    inc = e[e.status == 'included']
    frac = inc.n_forward / inc.n_total
    out += [f"### {DS[ds]}", "", s.round(3).to_markdown(index=False), "",
            f"Edges: {len(e)} expert, {len(inc)} included (support >= 5), {int((e.status == 'support < 5').sum())} support < 5, {int((e.status == 'never co-observed').sum())} never co-observed.",
            f"Per-edge P(cause first) over included edges: median {frac.median():.3f}, IQR [{frac.quantile(.25):.3f}; {frac.quantile(.75):.3f}], min {frac.min():.3f}, max {frac.max():.3f}.",
            f"Per-edge |delay| medians: median {inc.median_abs_delay_s.median():.1f} s; per-edge signed medians: median {inc.median_signed_delay_s.median():.1f} s.", ""]
    fj = f'E1_edge_order_jitter_{ds}.csv'
    if os.path.exists(fj): out += ["Order-only jitter:", "", pd.read_csv(fj, index_col=0).to_markdown(), ""]
# Figure 2: temporal reliability (two panels, one measure each; no dual axis)
if L3s:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'width_ratios': [2.0, 1.25]})
    for k, ds in enumerate(DS):
        if ds not in L3s: continue
        s, e = L3s[ds].set_index('statistic'), L3e[ds]; inc = e[e.status == 'included']; frac = (inc.n_forward / inc.n_total).values
        jit = (np.random.default_rng(k).random(len(frac)) - 0.5) * 0.36
        a1.scatter(k + jit, frac, s=9, color=COL[ds], alpha=0.45, linewidths=0, zorder=2)
        p = s.loc['P_cause_first']
        a1.add_patch(plt.Rectangle((k - 0.3, p.null_lo), 0.6, p.null_hi - p.null_lo, color='#d7d6d1', zorder=1, linewidth=0))
        a1.errorbar(k + 0.0, p.point, yerr=[[p.point - p.boot_lo], [p.boot_hi - p.point]], fmt='D', ms=6, color=INK, mfc=COL[ds], mec=SURF, mew=1.5, capsize=3, elinewidth=1.2, zorder=3)
        a1.text(k + 0.33, p.point, f"{p.point:.2f}", va='center', fontsize=8, color=INK)
        t = s.loc['tie_share']
        a2.bar(k, t.point, width=0.55, color=COL[ds], zorder=2)
        a2.errorbar(k, t.point, yerr=[[t.point - t.boot_lo], [t.boot_hi - t.point]], fmt='none', ecolor=INK, capsize=3, elinewidth=1.0, zorder=3)
        a2.text(k, t.boot_hi + 0.005, f"{t.point:.3f}", ha='center', va='bottom', fontsize=8, color=INK)
    for a, fs in ((a1, 9), (a2, 7.5)):
        a.set_xticks(range(len(DS))); a.set_xticklabels([DS[d].replace(' ', '\n') for d in DS], fontsize=fs)
    a1.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    a1.set_ylim(-0.02, 1.02); a1.set_ylabel('P(cause appears first)')
    a1.set_title('Expert edges: share of episodes where the cause appears first\ndots = edges (support >= 5); diamond = pair-weighted, 95% block bootstrap;\ngrey band = permutation null 95%', fontsize=8, loc='left', color=INK)
    a2.set_ylabel('tie share'); a2.set_title('Same-timestamp first appearances\n(pair-weighted, 95% bootstrap)', fontsize=8, loc='left', color=INK)
    a2.set_ylim(0, max(L3s[d].set_index('statistic').loc['tie_share'].boot_hi for d in L3s) * 1.3)
    fig.tight_layout(); [fig.savefig(f'fig2_temporal_reliability.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
# Figure 3: metric divergence (graph F1 vs structural-root micro/macro), panels per dataset, no mixing of scales
if L2:
    meths = ['DAG-topological oracle (not learnable)', 'learned global type prior', 'T6 episode precedence', 'THP graph root (holdout, converged)', 'THP graph root (holdout, capped at 20)',
             'earliest (tie-aware)', 'most frequent type', 'random pick']
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharey=True)
    for ax, ds in zip(axes, DS):
        h = L1[(L1.dataset == ds) & (L1['mode'] == 'holdout')] if len(L1) else L1
        hc, hk = h[h.run.str.contains('converged')], h[h.run.str.contains('capped')]
        ttl = (f"THP holdout graph F1:\nconverged {hc.f1.iloc[0]:.3f}, capped-20 {hk.f1.iloc[0]:.3f}" if len(hc) and len(hk) else "THP holdout graph F1:\nn/a")
        ax.set_title(f"{DS[ds]}\n{ttl}", fontsize=8.5, loc='left', color=INK)
        if ds not in L2: ax.text(0.5, 0.5, 'n/a', ha='center', transform=ax.transAxes); continue
        t = L2[ds]
        for i, m in enumerate(meths):
            if m not in t.index:
                ax.text(0.02, i, 'n/a (graph not learned yet)' if 'THP' in m else 'n/a', va='center', fontsize=7, color=INK2); continue
            a, b = t.loc[m, 'any-root acc'], t.loc[m, 'root-level macro recall']
            ax.plot([b, a], [i, i], color=GRID, lw=2, zorder=1, solid_capstyle='round')
            ax.scatter(a, i, s=40, marker='o', color='#2a78d6', edgecolor=SURF, linewidth=1.5, zorder=3)
            ax.scatter(b, i, s=40, marker='s', color='#eb6834', edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.set_xlim(0, 1.02); ax.set_xlabel('accuracy / recall')
    axes[0].set_yticks(range(len(meths))); axes[0].set_yticklabels([m.replace(' (not learnable)', '*').replace('THP graph root (holdout, ', 'THP root (').replace('capped at 20', 'capped 20') for m in meths]); axes[0].invert_yaxis()
    axes[0].scatter([], [], marker='o', color='#2a78d6', label='any-root accuracy (micro)'); axes[0].scatter([], [], marker='s', color='#eb6834', label='root-level macro recall')
    fig.legend(loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0), fontsize=8)
    fig.text(0.01, 0.005, '* uses the expert DAG: an upper bound showing the label is a function of the alarm-type set, not a method.  Graph F1 (titles) measures edge recovery, a different task from root selection; it is shown for reference only.', fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.88)); [fig.savefig(f'fig3_metric_divergence.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
open('SUMMARY_LAYERS.md', 'w').write('\n'.join(out)); print('\n'.join(out[:60]))
