"""G14 (pre-registered): sensitivity of real-data OTH to the smoothing width gamma. Selected G11 cells (offsets on, consistent compensator),
gamma in {0.25, 4} s (G11 used 1 s). Usage: python G14_GAMMA.py <huawei root>"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); os.chdir(os.path.join(HERE, '..'))
from OTH import fit, neighbourhoods
U = sys.argv[1]
SEL = {'18V_55N_Wireless': (120.0, 38, 0.5234, False, 300, 1e-3), '24V_439N_Microwave': (3.0, 79, 0.3519, True, 30, 1e-4), '25V_474N_Microwave': (3.0, 70, 0.2661, True, 30, 1e-3)}
E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[E.n_untied >= 20].copy(); E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
outp = os.path.join(HERE, 'G14_results.jsonl'); done = [json.loads(l) for l in open(outp)] if os.path.exists(outp) else []
for name, (trd, kT, thpF1, topo, binv, l1) in SEL.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D); NT = int(D.sum())
    dd = pd.read_csv(f'{P}/Alarm.csv'); t0 = dd.start_timestamp.min(); tr = dd[(dd.start_timestamp - t0) / 86400 < trd]
    n_dev = int(dd.device_id.max()) + 1; A = np.load(f'{P}/Topology.npy') > 0 if topo else np.zeros((n_dev, n_dev), bool); N = neighbourhoods(A, topo)
    t = (tr.start_timestamp - t0).values.astype(float); T = t.max() + 1; beta = 1 / binv; win = max(600.0, 4 / beta)
    sub = E[E.network == name]; rev = sub[(sub.forward_share < 0.5) & (sub.p < 0.01)][['cause', 'effect']].values
    for g in (0.25, 4.0):
        if any(r['network'] == name and r['gamma'] == g for r in done): continue
        al, o, f, npairs = fit(t, tr.alarm_id.values, tr.device_id.values, N, n_dev, K, T, True, l1=l1, win=win, beta=beta, comp='consistent', gamma=g)
        S = al.T.copy(); np.fill_diagonal(S, -np.inf); m = ~np.eye(K, dtype=bool); y = D[m]; s = S[m]; sel = np.zeros_like(y); sel[np.argsort(-s)[:kT]] = True; tp = int((sel & y).sum())
        r = dict(network=name, gamma=g, beta_inv_s=binv, l1=l1, THP_F1=thpF1, F1_at_kTHP=2 * tp / (kT + NT),
                 dir_acc_rev=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else None)
        done.append(r); open(outp, 'a').write(json.dumps(r) + '\n'); print(json.dumps(r), flush=True)
R = pd.DataFrame(done); open(os.path.join(HERE, 'G14_GAMMA.md'), 'w').write("# G14: OTH sensitivity to gamma (selected G11 cells; G11 used gamma = 1 s)\n\n" + R.round(4).to_markdown(index=False))
