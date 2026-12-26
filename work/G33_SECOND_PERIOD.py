"""G33 (pre-registered 2026-12-23): injected offsets on the second period of 18V. Usage: python3 G33_SECOND_PERIOD.py <huawei root> <out.csv>"""
import sys, numpy as np, pandas as pd
_a = sys.argv; U, OUTF = _a[1], _a[2]; sys.argv = [_a[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0])
name = '18V_55N_Wireless'; P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); n_dev = int(d.device_id.max()) + 1
d = d[(d.start_timestamp - t0) / 86400 >= 120.0].copy(); d['start_timestamp'] = d.start_timestamp - d.start_timestamp.min()
A = np.zeros((n_dev, n_dev), bool); N = neighbourhoods(A, False); tau = tau_of(D); Dm = tau.max()
base = order_check(d, D, 600); test = [e for e, v in base.items() if v != 'not testable']; rows = []; kthp = None
RES = '--resume' in _a
if RES: prev = pd.read_csv('G33_part1.csv'); kthp = int(prev.k_OTH.iloc[0]); rows = prev.to_dict('records')
for kind, B, seed in [('none', 0, 0), ('constructed', 30, 0), ('constructed', 120, 0), ('random', 30, 400), ('random', 30, 401)]:
    if RES and any(r['kind'] == kind and r['B'] == B and r['seed'] == seed for r in rows): continue
    o = np.zeros(K) if kind == 'none' else (np.random.default_rng(seed).integers(-B, B + 1, K).astype(float) if kind == 'random' else np.round(B * (Dm - tau) / Dm).astype(float))
    x = shifted(d, o); T = float(x.start_timestamp.max()) + 1.0; v = order_check(x, D, 600, test)
    X = pd.DataFrame({'event': x.alarm_id.values, 'timestamp': x.start_timestamp.values.astype(float), 'node': x.device_id.values})
    m = ttpm_class()(A.astype(float), delta=0.1, epsilon=1, max_hop=0, penalty='BIC', max_iter=300); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
    tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum())
    if kind == 'none': kthp = int(G.sum())
    f1, da, oh = oth_scores(x, D, N, n_dev, T, kthp, True)
    rows.append(dict(kind=kind, B=B, seed=seed, events=len(x), testable=len(test), parent_first=sum(a == 'parent first' for a in v.values()), child_first=sum(a == 'child first' for a in v.values()),
                     THP_edges=int(G.sum()), THP_F1=2 * tp / (int(G.sum()) + NT), THP_dir=tp / max(tp + wrong, 1), OTH_F1=f1, k_OTH=kthp)); print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(OUTF, index=False)
