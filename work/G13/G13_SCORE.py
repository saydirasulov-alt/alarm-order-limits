"""G13: score all estimators on the simulated datasets against the generating graph Dg and the expert DAG D, at k = r. Usage: python G13_SCORE.py <sim dir> <THP output dir>"""
import sys, os, glob, json, numpy as np, pandas as pd
SIM, THPD = sys.argv[1], sys.argv[2]; rows = []
def topk(S, k):
    K = len(S); S = S.astype(float).copy(); np.fill_diagonal(S, -np.inf); G = np.zeros(K * K, bool); G[np.argsort(-S.ravel())[:k]] = True; return G.reshape(K, K)
def f1(G, X): return 2 * (G & X).sum() / (G.sum() + X.sum())
for Q in sorted(glob.glob(f'{SIM}/SIM_*/SIM_*')):
    tag = os.path.basename(Q); meta = json.load(open(f'{Q}/meta.json'))
    D = np.load(f'{Q}/DAG.npy').astype(bool); Dg = np.load(f'{Q}/DAG_gen.npy').astype(bool); r = int(D.sum()); base = dict(dataset=tag, p=meta['p'], seed=meta['seed'], network=meta['network'][:3])
    for m in ('OTH', 'NPHC', 'SHP'):
        p = f'{Q}/score_{m}.npy'
        if os.path.exists(p): G = topk(np.load(p), r); rows.append(dict(base, method=m, F1_vs_Dg=f1(G, Dg), F1_vs_D=f1(G, D), edges=r))
    g = glob.glob(f'{THPD}/thp_graph_{tag}_full_hop1_delta0.1.npy')
    if g:
        G = np.load(g[0]).astype(bool); np.fill_diagonal(G, False); lg = glob.glob(f'{THPD}/thp_log_{tag}_full*.json'); conv = json.load(open(lg[0]))['converged'] if lg else None
        rows.append(dict(base, method='THP (own graph)', F1_vs_Dg=f1(G, Dg), F1_vs_D=f1(G, D), edges=int(G.sum()), converged=conv))
R = pd.DataFrame(rows); R.to_csv('G13_results.csv', index=False)
M = R.groupby(['network', 'p', 'method'])[['F1_vs_Dg', 'F1_vs_D']].mean().reset_index()
open('G13_SIMBASE.md', 'w').write("# G13: all estimators on the simulated logs (generating graph Dg vs expert DAG D)\n\n" + M.round(3).to_markdown(index=False) + "\n\n## All runs\n\n" + R.round(3).to_markdown(index=False))
print(M.round(3).to_string())
