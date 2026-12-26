"""G37b (amendment to G37, pre-registered 2026-12-25): OTH with offsets scored at the edge count of converged THP for the same seed.
Usage: python3 G37B_EQUAL_SIZE.py <huawei root> <out.csv>   (resumable)"""
import sys, os, time, numpy as np, pandas as pd
_a = sys.argv; U, OUTF = _a[1], _a[2]; sys.argv = [_a[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0])
d, D, A, n_dev = load('18V_55N_Wireless', 120.0, False); K = len(D); N = neighbourhoods(A, False); r = int(D.sum())
_g28 = pd.read_csv('G28_A_results.csv'); _g28 = _g28[(_g28.kind == 'random') & (_g28.B == 30) & _g28.seed.between(400, 404)][['B', 'seed', 'THP_edges', 'THP_F1']]   # the five 30 s seeds of G28
thp = pd.concat([pd.read_csv('G36_results.csv')[['B', 'seed', 'THP_edges', 'THP_F1']], _g28]).astype({'B': int, 'seed': int}).set_index(['B', 'seed']); assert len(thp) == 40 and thp.index.is_unique; g37 = pd.read_csv('G37_results.csv').set_index(['B', 'seed'])
rows = pd.read_csv(OUTF).to_dict('records') if os.path.exists(OUTF) else []
def f1_at(S, k):
    m = ~np.eye(K, dtype=bool); y = D[m]; s = S[m]; sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; return 2 * int((sel & y).sum()) / (k + r)
for B in (10, 30):
    for seed in range(400, 420):
        if any(x['B'] == B and x['seed'] == seed for x in rows): continue
        o = np.random.default_rng(seed).integers(-B, B + 1, K).astype(float); x = shifted(d, o); T = float(x.start_timestamp.max()) + 1.0; t1 = time.time()
        al, oo, f, npairs = fit(x.start_timestamp.values.astype(float), x.alarm_id.values, x.device_id.values, N, n_dev, K, T, offsets=True)
        S = al.T.copy(); np.fill_diagonal(S, -np.inf); k = int(thp.loc[(B, seed), 'THP_edges'])
        rows.append(dict(B=B, seed=seed, THP_edges=k, THP_F1=float(thp.loc[(B, seed), 'THP_F1']), OTH_F1_k38=f1_at(S, 38), OTH_F1_G37=float(g37.loc[(B, seed), 'OTH_F1']), OTH_F1_kTHP=f1_at(S, k), secs=round(time.time() - t1)))
        pd.DataFrame(rows).to_csv(OUTF, index=False); print(rows[-1], flush=True)
