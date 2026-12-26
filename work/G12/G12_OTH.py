"""G12 (pre-registered): OTH v2 (consistent compensator) on the CSL datasets. beta^-1 in {30,60,120,300} s, l1 1e-3, offsets on,
selection by held-out NLL on the second half; no-offset ablation at the selected beta. Resumable. Usage: python3 G12_OTH.py <k>"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path.insert(0, '..'); from OTH import fit, heldout_nll, neighbourhoods
from G12_common import load, evaluate
k = int(sys.argv[1]); D, d, P = load(k); _, te, _ = load(k, 'test'); K = len(D); A = pd.read_csv(f'G12_audit_ds{k}.csv')
full = pd.read_csv(f'{P}/Alarm.csv'); n_dev = int(full.device_id.max()) + 1
topo = os.path.exists(f'{P}/Topology.npy'); Adj = (np.load(f'{P}/Topology.npy', allow_pickle=False) > 0) if topo else np.zeros((n_dev, n_dev), bool)
N = neighbourhoods(Adj, topo); out = f'G12_OTH_ds{k}.jsonl'
done = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
tr_t = d.t.values; Ttr = tr_t.max() + 1; te_t = te.t.values - te.t.min(); Tte = te_t.max() + 1
def run(beta, offs):
    if any(r['beta_inv_s'] == round(1 / beta) and r['offsets'] == offs for r in done): return
    win = max(600.0, 4 / beta); t1 = time.time()
    al, o, f, npairs, mu = fit(tr_t, d.alarm_id.values, d.device_id.values, N, n_dev, K, Ttr, offs, l1=1e-3, win=win, beta=beta, return_mu=True, comp='consistent')
    h = heldout_nll(al, o, mu, te_t, te.alarm_id.values, te.device_id.values, N, n_dev, K, Tte, beta=beta, win=win, comp='consistent')
    r = evaluate(np.clip(al.T, 0, None), D, A); r.update(dataset=k, method='OTH', offsets=offs, beta_inv_s=round(1 / beta), heldout_nll=h, pairs=npairs,
                                                      offset_range_s=float(o.max() - o.min()), secs=round(time.time() - t1))
    np.save(f'G12_OTH_alpha_ds{k}_b{round(1 / beta)}_{"off" if offs else "nooff"}.npy', al)
    done.append(r); open(out, 'a').write(json.dumps(r) + '\n'); print(json.dumps(r), flush=True)
for b in (1 / 30, 1 / 60, 1 / 120, 1 / 300): run(b, True)
best = min((r for r in done if r['offsets']), key=lambda r: r['heldout_nll']); run(1 / best['beta_inv_s'], False)
