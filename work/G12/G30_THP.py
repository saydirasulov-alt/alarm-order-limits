"""G30, THP part (compute amendment in A2_PROTOCOL.md): converged THP on CSL datasets, unshifted and under the constructed shift at 30 and 120 s. Resumable.
Usage: python3 G30_THP.py <k>"""
import sys, os, json, time, importlib.util as iu, numpy as np, pandas as pd
sys.path.insert(0, '..'); from G12_common import load
import castle
sp = iu.spec_from_file_location("ttpm_mod", os.path.join(os.path.dirname(castle.__file__), "algorithms", "ttpm", "ttpm.py")); mod = iu.module_from_spec(sp); sp.loader.exec_module(mod)
k = int(sys.argv[1]); D, d0, P = load(k); K = len(D); Adj = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0; tau = np.zeros(K, int)
for _ in range(K):
    for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
for B in (0, 120, 30):
    out = f'G30_THP_ds{k}_B{B}.json'
    if os.path.exists(out): continue
    o = np.round(B * (tau.max() - tau) / tau.max()).astype(float); d = d0.assign(t=d0.t + o[d0.alarm_id.values]); d = d.assign(t=d.t - d.t.min())
    t1 = time.time(); X = pd.DataFrame({'event': d.alarm_id.values, 'timestamp': d.t.values.astype(float), 'node': d.device_id.values})
    m = mod.TTPM(Adj.astype(float), delta=0.1, epsilon=1, max_hop=1, penalty='BIC', max_iter=300); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
    tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum())
    r = dict(dataset=k, kind='none' if B == 0 else 'constructed', B=B, THP_edges=int(G.sum()), THP_F1=2 * tp / (int(G.sum()) + int(D.sum())), THP_dir=tp / max(tp + wrong, 1), secs=round(time.time() - t1)); open(out, 'w').write(json.dumps(r)); print(json.dumps(r), flush=True)
