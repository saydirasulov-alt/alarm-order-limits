"""G20/G22: OTH v2 on a prepared dataset (Alarm.csv / Alarm_test.csv / meta.json), beta by held-out surrogate score, no-offset ablation. Resumable.
Usage: python SPLIT_OTH.py <base dir> <tag>"""
import sys, os, json, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); from OTH import fit, heldout_nll, neighbourhoods
BASE, tag = sys.argv[1], sys.argv[2]; out = os.path.join(HERE, f'OTH_{tag}.jsonl'); done = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
Q = f'{BASE}/{tag}/{tag}'; m = json.load(open(f'{Q}/meta.json')); D = np.load(f'{Q}/DAG.npy', allow_pickle=False).astype(bool); K = len(D); n = m['n_dev']
topo = os.path.exists(f'{Q}/Topology.npy'); A = (np.load(f'{Q}/Topology.npy', allow_pickle=False) > 0) if topo else np.zeros((n, n), bool); N = neighbourhoods(A, topo)
tr = pd.read_csv(f'{Q}/Alarm.csv'); te = pd.read_csv(f'{Q}/Alarm_test.csv'); t = (tr.start_timestamp - m['t0']).values.astype(float); T = t.max() + 1
tt = (te.start_timestamp - te.start_timestamp.min()).values.astype(float); Tt = tt.max() + 1
def run(binv, offs):
    if any(x['beta_inv_s'] == binv and x['offsets'] == offs for x in done): return
    beta = 1 / binv; win = max(600.0, 4 / beta); t1 = time.time()
    al, o, f, npairs, mu = fit(t, tr.alarm_id.values, tr.device_id.values, N, n, K, T, offs, l1=1e-3, win=win, beta=beta, return_mu=True, comp='consistent')
    h = heldout_nll(al, o, mu, tt, te.alarm_id.values, te.device_id.values, N, n, K, Tt, beta=beta, win=win, comp='consistent')
    np.save(f'{HERE}/OTH_alpha_{tag}_b{binv}_{"off" if offs else "nooff"}.npy', al)
    x = dict(tag=tag, beta_inv_s=binv, offsets=offs, heldout=h, objective=f, pairs=npairs, events=len(t), secs=round(time.time() - t1)); done.append(x); open(out, 'a').write(json.dumps(x) + '\n'); print(json.dumps(x), flush=True)
for b in (30, 60, 120, 300): run(b, True)
best = min((x for x in done if x['offsets']), key=lambda x: x['heldout']); run(best['beta_inv_s'], False); print('DONE', tag, flush=True)
