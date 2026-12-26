"""G36 (pre-registered 2026-12-23): converged THP on the 18V training period under random offsets, more seeds. Resumable.
Usage: python3 G36_SEEDS.py <huawei root> <B> <seed from> <seed to> <out.csv>"""
import sys, os, numpy as np, pandas as pd
_a = sys.argv; U, B, s0, s1, OUTF = _a[1], int(_a[2]), int(_a[3]), int(_a[4]), _a[5]; sys.argv = [_a[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0])
d, D, A, n_dev = load('18V_55N_Wireless', 120.0, False); K = len(D); NT = int(D.sum()); rows = pd.read_csv(OUTF).to_dict('records') if os.path.exists(OUTF) else []
for seed in range(s0, s1 + 1):
    if any(r['B'] == B and r['seed'] == seed for r in rows): continue
    o = np.random.default_rng(seed).integers(-B, B + 1, K).astype(float); x = shifted(d, o)
    X = pd.DataFrame({'event': x.alarm_id.values, 'timestamp': x.start_timestamp.values.astype(float), 'node': x.device_id.values})
    m = ttpm_class()(A.astype(float), delta=0.1, epsilon=1, max_hop=0, penalty='BIC', max_iter=300); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
    tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum()); rows.append(dict(B=B, seed=seed, THP_edges=int(G.sum()), THP_F1=2 * tp / (int(G.sum()) + NT), THP_dir=tp / max(tp + wrong, 1))); pd.DataFrame(rows).to_csv(OUTF, index=False); print(rows[-1], flush=True)
