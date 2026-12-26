"""G30 (pre-registered 2026-12-23 in A2_PROTOCOL.md): known offsets injected into the CSL datasets 1, 2, 3, 5.
One process per (dataset, condition); resumable. Usage: python3 G30_CSL_INJECT.py <k> <cond index 0..4> [--smoke]
Conditions: 0 none, 1 constructed 30, 2 constructed 120, 3 random 30 seed 400, 4 random 30 seed 401. Needs gcastle 1.0.4 importable (THP)."""
import sys, os, json, time, importlib.util as iu, numpy as np, pandas as pd
sys.path.insert(0, '..'); from OTH import fit, neighbourhoods
from G12_common import load, order_audit, evaluate
k, ci = int(sys.argv[1]), int(sys.argv[2]); SMOKE = '--smoke' in sys.argv
kind, B, seed = [('none', 0, 0), ('constructed', 30, 0), ('constructed', 120, 0), ('random', 30, 400), ('random', 30, 401)][ci]
out = f'G30_ds{k}_c{ci}{"_smoke" if SMOKE else ""}.json'
if os.path.exists(out): sys.exit(0)
lock = out + '.lock'
try:
    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))   # one process per (dataset, condition)
except FileExistsError:
    sys.exit(0)
D, d, P = load(k); K = len(D)
if SMOKE: d = d[d.t < 0.25 * 86400]
tau = np.zeros(K, int)
for _ in range(K):
    for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
o = np.zeros(K) if kind == 'none' else (np.random.default_rng(seed).integers(-B, B + 1, K).astype(float) if kind == 'random' else np.round(B * (tau.max() - tau) / tau.max()).astype(float))
d = d.assign(t=d.t + o[d.alarm_id.values]); d = d.assign(t=d.t - d.t.min())
full = pd.read_csv(f'{P}/Alarm.csv'); n_dev = int(full.device_id.max()) + 1
Adj = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0; N = neighbourhoods(Adj, True); T = float(d.t.max()) + 1.0
A = order_audit(D, d); r = dict(dataset=k, kind=kind, B=B, seed=seed, events=len(d), forward=int((A.status == 'forward').sum()), reversed=int((A.status == 'reversed').sum()), ns=int((A.status == 'ns').sum()))
for offs in (True, False):
    t1 = time.time(); al, oh, f, npairs = fit(d.t.values, d.alarm_id.values, d.device_id.values, N, n_dev, K, T, offs, l1=1e-3, win=600.0, beta=1 / 30, comp='consistent')
    e = evaluate(np.clip(al.T, 0, None), D, A); tag = 'OTH' if offs else 'OTHno'; r[tag + '_F1'] = e['F1_at_k']; r[tag + '_dir'] = e['dir_acc_all']; r[tag + '_secs'] = round(time.time() - t1)
    if offs: r['offsets_injected'] = o.tolist(); r['offsets_estimated'] = np.asarray(oh).tolist()
    open(out + '.part', 'w').write(json.dumps(r))
import castle
sp = iu.spec_from_file_location("ttpm_mod", os.path.join(os.path.dirname(castle.__file__), "algorithms", "ttpm", "ttpm.py")); mod = iu.module_from_spec(sp); sp.loader.exec_module(mod)
t1 = time.time(); X = pd.DataFrame({'event': d.alarm_id.values, 'timestamp': d.t.values.astype(float), 'node': d.device_id.values})
m = mod.TTPM(Adj.astype(float), delta=0.1, epsilon=1, max_hop=1, penalty='BIC', max_iter=(3 if SMOKE else 300)); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
tp = int((G & D).sum()); r.update(THP_edges=int(G.sum()), THP_F1=2 * tp / (int(G.sum()) + int(D.sum())), THP_secs=round(time.time() - t1))
open(out, 'w').write(json.dumps(r)); os.remove(out + '.part'); print(json.dumps({a: b for a, b in r.items() if not a.startswith('offsets_')}))
