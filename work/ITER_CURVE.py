"""Graph quality along the hill-climbing path, from the saved per-iteration graphs (evaluation only: the expert DAG never
stops or steers the search).
For each penalty: iteration k -> edges, TP, FP, FN, precision, recall, F1, SHD; plus the share of correct edges among
those added after iteration 20, the iteration where the two penalties' paths first differ, and the final graph versus the
post hoc maximum. The maximum is chosen with the expert DAG: an oracle-selected iteration, not a model result.
Outputs: ITER_CURVE_18V.csv, ITER_CURVE_18V.md, fig4_iteration_curve.png/.pdf
Usage: python3 ITER_CURVE.py <18V DAG.npy>"""
import sys, glob, re, json, os, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
G = np.load(sys.argv[1]).astype(bool); np.fill_diagonal(G, False); K = len(G); NT = int(G.sum())
def shd(L):
    return int((G & ~L & ~L.T).sum() + (L & ~G & ~G.T).sum() + (L & ~G & G.T).sum())
rows, paths = [], {}
for pen, suf in (('BIC', ''), ('AIC', '_AIC')):
    fs = sorted(glob.glob(f'thp_graph_18V_55N_Wireless_full_hop0_delta0.1{suf}_iter*.npy'), key=lambda f: int(re.search(r'iter(\d+)', f).group(1)))
    if suf == '': fs = [f for f in fs if '_AIC' not in f]
    paths[pen] = []
    for f in fs:
        k = int(re.search(r'iter(\d+)', f).group(1)) + 1                 # graph after k completed iterations
        L = np.load(f).astype(bool); np.fill_diagonal(L, False); assert L.shape == (K, K)
        tp = int((L & G).sum()); e = int(L.sum()); fp, fn = e - tp, NT - tp
        p = tp / e if e else 0; r = tp / NT; f1 = 2 * tp / (e + NT)
        rev = int((L & ~G & G.T).sum())
        prev = paths[pen][-1] if paths[pen] else np.zeros_like(L)
        added, removed = L & ~prev, prev & ~L
        rows.append(dict(penalty=pen, iteration=k, edges=e, TP=tp, FP=fp, FN=fn, reversed=rev, precision=p, recall=r, F1=f1, SHD=shd(L),
                         F1_max_possible=2 * min(e, NT) / (e + NT), added=int(added.sum()), removed=int(removed.sum()),
                         added_correct=int((added & G).sum()), added_reversed=int((added & ~G & G.T).sum())))
        paths[pen].append(L)
    ck = f'thp_ckpt_18V_55N_Wireless_full_hop0_delta0.1{suf}.pkl'
    if os.path.exists(ck):
        st = pickle.load(open(ck, 'rb')); rows_pen = [r for r in rows if r['penalty'] == pen]
        if rows_pen: rows_pen[-1]['final_state'] = f"next_iter={st['next_iter']}, converged={st['done']}"
R = pd.DataFrame(rows); R.to_csv('ITER_CURVE_18V.csv', index=False)
md = ["# 18V THP: graph quality along the hill-climbing path (BIC and AIC, delta 0.1, full data)", "",
      "The expert DAG is used only to score the saved graphs. The best iteration is an oracle-selected post hoc maximum and is not a model result.", ""]
for pen in ('BIC', 'AIC'):
    S = R[R.penalty == pen]
    if S.empty: md += [f"## {pen}: n/a", ""]; continue
    last = S.iloc[-1]; best = S.loc[S.F1.idxmax()]; a20 = S[S.iteration == 20]
    after = S[S.iteration > 20]
    add_tp = (last.TP - a20.TP.iloc[0]) if len(a20) else np.nan; add_e = (last.edges - a20.edges.iloc[0]) if len(a20) else np.nan
    L20, Llast = paths[pen][19] if len(paths[pen]) >= 20 else None, paths[pen][-1]
    kept = bool(L20 is not None and np.array_equal(L20 & Llast, L20))
    new = (Llast & ~L20) if L20 is not None else None
    tot_removed = int(S.removed.sum())
    md += [f"## {pen}", "",
           f"- Last saved iteration: {int(last.iteration)} ({last.get('final_state', 'state n/a')}); edges {int(last.edges)}, TP {int(last.TP)}, F1 {last.F1:.4f}, SHD {int(last.SHD)}.",
           f"- Net change after iteration 20: edges +{int(add_e) if add_e == add_e else 'n/a'}, TP +{int(add_tp) if add_tp == add_tp else 'n/a'}.",
           f"- Edge-set check: every edge of iteration 20 kept in the last graph: {kept}; edges removed at any step: {tot_removed}; "
           f"every step adds exactly one edge: {bool((S.added.iloc[:-1] == 1).all() and (S.removed == 0).all())} (the last step adds {int(S.added.iloc[-1])}: "
           f"{'the convergence step, no improving change' if S.added.iloc[-1] == 0 else 'see table'}).",
           (f"- Edges present at the last iteration but not at iteration 20: {int(new.sum())}; correct {int((new & G).sum())} ({(new & G).sum() / max(new.sum(), 1):.2f}), "
            f"reversed {int((new & ~G & G.T).sum())}, wrong otherwise {int((new & ~G & ~G.T).sum())}." if new is not None else "- n/a"),
           f"- Reversed edges (counted once in SHD): iteration 20: {int(a20.reversed.iloc[0]) if len(a20) else 'n/a'}; last: {int(last.reversed)}.",
           f"- Post hoc maximum (oracle-selected): F1 {best.F1:.4f} at iteration {int(best.iteration)} ({int(best.edges)} edges, TP {int(best.TP)}). Final minus max: {last.F1 - best.F1:+.4f}.",
           f"- Published reference F1 0.5765 reached at any iteration: {'yes, first at iteration ' + str(int(S[S.F1 >= 0.5765].iteration.min())) if (S.F1 >= 0.5765).any() else 'no'}.", ""]
if paths.get('BIC') and paths.get('AIC'):
    n = min(len(paths['BIC']), len(paths['AIC']))
    diff = [k + 1 for k in range(n) if not np.array_equal(paths['BIC'][k], paths['AIC'][k])]
    md += [f"BIC and AIC paths: identical through iteration {diff[0] - 1 if diff else n}" + (f"; first differ at iteration {diff[0]}." if diff else " (the end of the shorter saved path)."), ""]
md += [R.round(4).to_markdown(index=False)]
open('ITER_CURVE_18V.md', 'w').write('\n'.join(md)); print('\n'.join(md[:20]))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for pen, c, mk, lw, ms, z, dy in (('AIC', '#eb6834', 's', 1.4, 3.0, 2, -12), ('BIC', '#2a78d6', 'o', 3.2, 0, 3, 10)):
    S = R[R.penalty == pen]
    if S.empty: continue
    ax.plot(S.edges, S.F1, color=c, lw=lw, marker=mk if ms else None, ms=ms, zorder=z, label=f'{pen} (achieved F1)')
    ax.scatter([S.edges.iloc[-1]], [S.F1.iloc[-1]], s=36, color=c, edgecolor='#fcfcfb', linewidth=1.5, zorder=4)
    ax.annotate(f"{pen} converged: {S.F1.iloc[-1]:.3f} ({int(S.edges.iloc[-1])} edges)", (S.edges.iloc[-1], S.F1.iloc[-1]), xytext=(-6, dy), textcoords='offset points',
                fontsize=7.5, color='#0b0b0b', ha='right', va='center')
e = np.arange(1, max(R.edges.max(), 70) + 1)
ax.plot(e, 2 * np.minimum(e, NT) / (e + NT), color='#52514e', lw=1, ls=(0, (3, 3)), label='max possible F1 for that edge count')
ax.axhline(0.5765, color='#52514e', lw=0.8, ls=(0, (1, 2))); ax.text(1, 0.5765 + 0.012, 'published 0.5765 (reference)', fontsize=7.5, color='#52514e')
ax.axvline(20, color='#c3c2b7', lw=0.8); ax.text(20.5, 0.03, 'default max_iter = 20', fontsize=7.5, color='#52514e')
ax.set_xlabel('edges in learned graph (= completed iterations)'); ax.set_ylabel('graph F1 vs expert DAG'); ax.set_ylim(0, 1)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(color='#e4e3df', lw=0.6); ax.legend(frameon=False, fontsize=7.5, loc='lower right')
ax.text(1, 0.93, 'BIC and AIC graphs are identical through iteration 51; BIC then stops, AIC adds 10 more edges', fontsize=7.5, color='#52514e')
ax.set_title('18V wireless, THP full data, delta 0.1: F1 along the search path', fontsize=9, loc='left')
fig.tight_layout(); [fig.savefig(f'fig4_iteration_curve.{x}', dpi=200) for x in ('png', 'pdf')]
