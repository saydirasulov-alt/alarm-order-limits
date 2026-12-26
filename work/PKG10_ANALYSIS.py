"""Package 10: holdout THP paths on all three networks, from saved per-iteration graphs (evaluation only; the expert DAG never
steers the search). Pre-stated in A2_PROTOCOL.md (package 10 freeze): main result = graph at the learner's own stopping point;
the oracle-selected post hoc maximum is diagnostic only. 18V uses its HOLDOUT path here (not full), so the three curves share
the same data regime (training period only).
Outputs:
  PKG10_PATHS.csv            per-iteration metrics, three networks
  PKG10_SUMMARY.md           final / iteration-20 / post hoc max, monotonicity, ID mapping, SHD self-test
  PKG10_EDGE_LEVEL.csv/.md   expert-edge temporal order (training episodes, E1_EDGE_ORDER_AUDIT) vs THP final status
  fig5_holdout_paths.png/.pdf
Usage: python3 PKG10_ANALYSIS.py <huawei root dir containing <name>/<name>/{Alarm.csv,DAG.npy}>"""
import sys, os, glob, re, json, numpy as np, pandas as pd, matplotlib
from scipy.stats import mannwhitneyu, spearmanr
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from alarm_index import mapping_record
U = sys.argv[1]
RUNS = [('18V_55N_Wireless', 'thp_graph_18V_55N_Wireless_holdout_hop0_delta0.1', 'thp_log_18V_55N_Wireless_holdout_hop0_delta0.1.json'),
        ('24V_439N_Microwave', 'thp_graph_24V_439N_Microwave_holdout_hop1_delta0.1', 'thp_log_24V_439N_Microwave_holdout_hop1_delta0.1.json'),
        ('25V_474N_Microwave', 'thp_graph_25V_474N_Microwave_holdout_hop1_delta0.1', 'thp_log_25V_474N_Microwave_holdout_hop1_delta0.1.json')]
def shd(L, G): return int((G & ~L & ~L.T).sum() + (L & ~G & ~G.T).sum() + (L & ~G & G.T).sum())
# SHD self-test: one missing, one extra, one reversed -> 3
G0 = np.zeros((4, 4), bool); G0[0, 1] = G0[1, 2] = G0[2, 3] = True
L0 = np.zeros((4, 4), bool); L0[1, 0] = True; L0[1, 2] = True; L0[0, 3] = True
assert shd(L0, G0) == 3, 'SHD self-test failed'
rows, md, edge_rows = [], ["# Package 10: holdout THP paths, three networks (BIC, delta 0.1, converged)", "",
      "Main result = graph at the learner's own stopping point. 'Post hoc max' is selected WITH the expert DAG (oracle) and is diagnostic only.",
      "All three paths are holdout (training period only); 18V full-data results stay in the reproduction layer (ITER_CURVE_18V.md).", "",
      "SHD self-test (1 missing + 1 extra + 1 reversed = 3): PASS", ""], []
summ = []
for name, stem, logf in RUNS:
    P = f'{U}/{name}/{name}'; G = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(G, False); K, NT = len(G), int(G.sum())
    log = json.load(open(logf)); assert log['converged'] is True and log['mode'] == 'holdout', f'{name}: not a converged holdout log'
    ids = pd.read_csv(f'{P}/Alarm.csv', usecols=['alarm_id']).alarm_id.unique()
    MAP = mapping_record(ids, G.shape); assert log['index_map_sha256'] == MAP['canonical_sha256'], f'{name}: ID mapping mismatch'
    fs = sorted(glob.glob(f'{stem}_iter*.npy'), key=lambda f: int(re.search(r'iter(\d+)', f).group(1)))
    idx = [int(re.search(r'iter(\d+)', f).group(1)) for f in fs]; assert idx == list(range(len(fs))), f'{name}: gap in saved iterations'
    final = np.load(f'{stem}.npy').astype(bool); np.fill_diagonal(final, False)
    path, prev = [], np.zeros((K, K), bool)
    for k, f in enumerate(fs, 1):
        L = np.load(f).astype(bool); np.fill_diagonal(L, False); assert L.shape == (K, K)
        tp, e = int((L & G).sum()), int(L.sum()); add, rem = L & ~prev, prev & ~L
        rows.append(dict(network=name, iteration=k, edges=e, TP=tp, FP=e - tp, FN=NT - tp, reversed=int((L & ~G & G.T).sum()),
                         precision=tp / e if e else 0, recall=tp / NT, F1=2 * tp / (e + NT), SHD=shd(L, G),
                         added=int(add.sum()), removed=int(rem.sum()), added_correct=int((add & G).sum())))
        path.append(L); prev = L
    S = pd.DataFrame([r for r in rows if r['network'] == name])
    assert np.array_equal(path[-1], final), f'{name}: last saved iteration differs from final graph'
    assert int(final.sum()) == log['edges'] and int((final & G).sum()) == log['tp'], f'{name}: saved graph does not reproduce logged edges/TP'
    mono = bool((S.removed == 0).all()); one = bool((S.added.iloc[:-1] == 1).all()) if len(S) > 1 else True
    last, best = S.iloc[-1], S.loc[S.F1.idxmax()]; a20 = S[S.iteration == 20].iloc[0]
    # discovery order of correct edges: first iteration at which each learned edge appears
    first_it = {}
    for k, L in enumerate(path, 1):
        for (i, j) in zip(*np.where(L)):
            first_it.setdefault((int(i), int(j)), k)
    # edge level: expert edges, temporal order on training episodes
    EO = pd.read_csv(f'E1_edge_order_{name}.csv')
    for r in EO.itertuples():
        c, ef = int(r.cause), int(r.effect); nd = r.n_forward + r.n_reverse
        status = 'found' if final[c, ef] else ('reversed' if final[ef, c] else 'missed')
        edge_rows.append(dict(network=name, cause=c, effect=ef, n_total=int(r.n_total), n_untied=int(nd), tie_share=r.n_tied / r.n_total if r.n_total else np.nan,
                              forward_share=r.n_forward / nd if nd else np.nan, audit_status=r.status, thp_status=status,
                              first_iteration=first_it.get((c, ef), first_it.get((ef, c), np.nan))))
    summ.append(dict(network=name, expert_edges=NT, iterations=int(last.iteration), converged=log['converged'],
                     edges=int(last.edges), TP=int(last.TP), FP=int(last.FP), reversed=int(last.reversed), precision=last.precision,
                     recall=last.recall, F1=last.F1, SHD=int(last.SHD), F1_iter20=a20.F1, SHD_iter20=int(a20.SHD),
                     posthoc_max_F1=best.F1, posthoc_max_iter=int(best.iteration), monotone=mono, one_edge_per_step=one,
                     map_sha=MAP['canonical_sha256'][:12]))
R = pd.DataFrame(rows); R.to_csv('PKG10_PATHS.csv', index=False)
SM = pd.DataFrame(summ)
md += ["## Graph recovery at the learner's stopping point (holdout)", "", SM.round(4).to_markdown(index=False), "",
       "- `monotone`: no edge removed at any step; `one_edge_per_step`: every step before convergence adds exactly one edge (the last step adds none).",
       "- `F1_iter20`: graph after 20 iterations (gcastle default max_iter=20) on the same path.", ""]
E = pd.DataFrame(edge_rows); E.to_csv('PKG10_EDGE_LEVEL.csv', index=False)
em = ["# Edge-level: temporal order of expert edges vs THP final status (holdout graphs; order measured on the same training episodes)", "",
      "forward_share = P(cause alarm first | both present, untied), first-appearance pairing, training episodes (E1_EDGE_ORDER_AUDIT.py).",
      "Exploratory (not pre-registered as a confirmatory test); Mann-Whitney two-sided; edges with no untied co-occurrence excluded.", ""]
for name in [r[0] for r in RUNS] + ['pooled']:
    X = E if name == 'pooled' else E[E.network == name]
    X = X[X.n_untied > 0]
    g = X.groupby('thp_status').forward_share.agg(['count', 'median', 'mean']).round(3)
    f, m = X[X.thp_status == 'found'].forward_share, X[X.thp_status != 'found'].forward_share
    p = mannwhitneyu(f, m, alternative='two-sided').pvalue if len(f) and len(m) else np.nan
    Fd = X[X.thp_status == 'found']; rho = spearmanr(Fd.first_iteration, Fd.forward_share) if len(Fd) > 2 else None
    em += [f"## {name}", "", g.to_markdown(), "",
           f"- found vs (missed + reversed): median forward_share {f.median():.3f} vs {m.median():.3f}; Mann-Whitney p = {p:.3g} (n = {len(f)} vs {len(m)})",
           f"- among found edges, Spearman(first_iteration, forward_share) = {rho.statistic:+.3f} (p = {rho.pvalue:.3g})" if rho is not None else "- n/a", ""]
open('PKG10_EDGE_LEVEL.md', 'w').write('\n'.join(em))
open('PKG10_SUMMARY.md', 'w').write('\n'.join(md))
print('\n'.join(md)); print('\n'.join(em))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
cols = {'18V_55N_Wireless': '#2a78d6', '24V_439N_Microwave': '#eb6834', '25V_474N_Microwave': '#1f9e6e'}
for name, *_ in RUNS:
    S = R[R.network == name]; c = cols[name]
    ax.plot(S.edges, S.F1, color=c, lw=2, label=f'{name.split("_")[0]} {name.split("_")[-1].lower()} ({int(SM[SM.network == name].expert_edges.iloc[0])} expert edges)')
    ax.scatter([S.edges.iloc[-1]], [S.F1.iloc[-1]], s=34, color=c, edgecolor='#fcfcfb', linewidth=1.4, zorder=4)
    ax.annotate(f"{S.F1.iloc[-1]:.3f}", (S.edges.iloc[-1], S.F1.iloc[-1]), xytext=(5, 0), textcoords='offset points', fontsize=7.5, va='center')
ax.axvline(20, color='#c3c2b7', lw=0.8); ax.text(20.6, 0.93, 'default max_iter = 20', fontsize=7.5, color='#52514e')
ax.set_xlabel('edges in learned graph'); ax.set_ylabel('graph F1 vs expert DAG'); ax.set_ylim(0, 1)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(color='#e4e3df', lw=0.6); ax.legend(frameon=False, fontsize=7.5, loc='upper right', bbox_to_anchor=(1, 0.88))
ax.set_title('THP holdout (training period only), BIC, delta 0.1: F1 along the search path; dot = learner stops', fontsize=8.5, loc='left')
fig.tight_layout(); [fig.savefig(f'fig5_holdout_paths.{x}', dpi=200) for x in ('png', 'pdf')]
