"""G19 (pre-registered): OTH optimisation robustness on one Huawei network. Resumable. Usage: python G19_MULTI.py <huawei root> <network name>"""
import sys, os, json, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); from OTH import fit, heldout_nll, neighbourhoods
U, name = sys.argv[1], sys.argv[2]
NETS = {'18V_55N_Wireless': (120.0, 38, False, 300, 1e-3, (600, 1200)), '24V_439N_Microwave': (3.0, 79, True, 30, 1e-4, (5, 10, 15)), '25V_474N_Microwave': (3.0, 70, True, 30, 1e-3, (5, 10, 15))}
trd, kT, topo, bsel, l1, ext = NETS[name]; out = os.path.join(HERE, f'G19_{name[:3]}.jsonl'); done = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False); K = len(D); r = int(D.sum())
dd = pd.read_csv(f'{P}/Alarm.csv'); t0 = dd.start_timestamp.min(); day = (dd.start_timestamp - t0) / 86400; n = int(dd.device_id.max()) + 1
A = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0 if topo else np.zeros((n, n), bool); N = neighbourhoods(A, topo); tr, te = dd[day < trd], dd[day >= trd]
ttr = (tr.start_timestamp - t0).values.astype(float); Ttr = ttr.max() + 1; tte = (te.start_timestamp - te.start_timestamp.min()).values.astype(float); Tte = tte.max() + 1
def f1k(al, k):
    S = al.T.copy(); np.fill_diagonal(S, -np.inf); m = ~np.eye(K, dtype=bool); y = D[m]; s = S[m]; sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; return 2 * int((sel & y).sum()) / (k + r)
def run(label, binv, seed, steps, ia, io):
    if any(x['label'] == label for x in done): return
    beta = 1 / binv; win = max(600.0, 4 / beta); t1 = time.time()
    al, o, f, npairs, mu = fit(ttr, tr.alarm_id.values, tr.device_id.values, N, n, K, Ttr, True, steps=steps, l1=l1, seed=seed, win=win, beta=beta, return_mu=True, comp='consistent', init_al=ia, init_o=io)
    h = heldout_nll(al, o, mu, tte, te.alarm_id.values, te.device_id.values, N, n, K, Tte, beta=beta, win=win, comp='consistent')
    np.save(f'{HERE}/G19_alpha_{name[:3]}_{label}.npy', al)
    x = dict(network=name[:3], label=label, beta_inv_s=binv, l1=l1, seed=seed, steps=steps, objective=f, heldout=h, F1_at_kTHP=f1k(al, kT), F1_at_r=f1k(al, r), offset_range=float(o.max() - o.min()), pairs=npairs, secs=round(time.time() - t1))
    done.append(x); open(out, 'a').write(json.dumps(x) + '\n'); print(json.dumps(x), flush=True)
run('seed0', bsel, 0, 3000, 0.01, 0.0)
for sd in (1, 2, 3, 4): run(f'seed{sd}', bsel, sd, 3000, 1.0, 0.5)
run('steps6000', bsel, 0, 6000, 0.01, 0.0)
for b in ext: run(f'beta{b}', b, 0, 3000, 0.01, 0.0)
print('DONE', name, flush=True)
