"""Calibration of the OCC order-reliability tests on simulated logs with NO causal relation between types.
Null A: independent homogeneous Poisson types with unequal rates. Null B: the same with a common burst modulation (all types more active in random bursts).
Power: one type excites another with an exponential delay. Reports the share of testable 'edges' rejected at alpha by (i) the binomial test against 0.5,
(ii) a binomial test against n_c/(n_c+n_e) (the rate-matched null of an earlier draft), (iii) the conditional randomisation test used by occ_audit.py.
Usage: python occ_calibration.py [replicates=40]"""
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
from occ_audit import order_reliability
REP = int(sys.argv[1]) if len(sys.argv) > 1 else 40; K = 12; ALPHA = 0.01; rows = []
def sim(rng, mode):
    rates = np.geomspace(1, 20, K) / 6000.0; T = 30 * 86400.0; ev = []
    if mode == 'B':                                                             # common bursts: 10% of the time, all rates x8
        starts = np.sort(rng.uniform(0, T, int(T / 3000)))
    for k in range(K):
        t = rng.uniform(0, T, rng.poisson(rates[k] * T))
        if mode == 'B':
            for s0 in starts: t = np.r_[t, rng.uniform(s0, s0 + 300, rng.poisson(rates[k] * 300 * 7))]
        ev.append(np.c_[t, np.full(len(t), k)])
    if mode == 'P':                                                             # planted: type 0 excites type 5 (0.5 children, mean delay 30 s)
        par = ev[0][:, 0]; m = rng.random(len(par)) < 0.5; ev.append(np.c_[par[m] + rng.exponential(30, int(m.sum())), np.full(int(m.sum()), 5)])
    E = np.vstack(ev); E = E[np.argsort(E[:, 0])]
    return pd.DataFrame({'alarm_id': E[:, 1].astype(int), 'device_id': 0, 'start_timestamp': np.round(E[:, 0])})
for mode in ('A', 'B', 'P'):
    for rep in range(REP):
        rng = np.random.default_rng(1000 * 'ABP'.index(mode) + rep); d = sim(rng, mode); R = np.zeros((K, K), bool)
        pairs = [(i, j) for i in range(K) for j in range(K) if i != j]; sel = rng.choice(len(pairs), 40, replace=False)
        for s in sel: R[pairs[s]] = True
        if mode == 'P': R[0, 5] = True; R[5, 0] = False
        E, S = order_reliability(d, R, None, None, 60.0, 20, ALPHA, n_boot=200, seed=rep, n_perm=300); T_ = E[E.testable]; cnt = np.bincount(d.alarm_id.values, minlength=K)
        prate = np.array([binomtest(int(f), int(f + r), cnt[p] / (cnt[p] + cnt[c])).pvalue for f, r, p, c in zip(T_.n_parent_first, T_.n_child_first, T_.parent, T_.child)])
        nul = T_ if mode != 'P' else T_[~((T_.parent == 0) & (T_.child == 5))]; nm = np.ones(len(T_), bool) if mode != 'P' else ~((T_.parent == 0) & (T_.child == 5)).values
        row = dict(mode=mode, rep=rep, testable=len(nul), rej_binom05=float((nul.p_value < ALPHA).mean()), rej_rate=float((prate[nm] < ALPHA).mean()), rej_conditional=float((nul.p_value_conditional < ALPHA).mean()))
        if mode == 'P':
            pl = T_[(T_.parent == 0) & (T_.child == 5)]; row['planted_detected_conditional'] = float((pl.p_value_conditional < ALPHA).mean()) if len(pl) else np.nan
        rows.append(row)
Rr = pd.DataFrame(rows); Rr.to_csv('occ_calibration.csv', index=False); M = Rr.groupby('mode')[['testable', 'rej_binom05', 'rej_rate', 'rej_conditional', 'planted_detected_conditional']].mean()
M.index = ['A: independent Poisson, unequal rates', 'B: independent, common bursts', 'P: one planted excitation (other pairs)']
open('occ_calibration.md', 'w').write(f'# Calibration of the OCC order tests (alpha = {ALPHA}, {REP} replicates, {K} types)\n\nRejection rate among testable pairs with no causal relation; the last column is the detection rate of the planted pair.\n\n' + M.round(3).to_markdown() + '\n'); print(open('occ_calibration.md').read())
