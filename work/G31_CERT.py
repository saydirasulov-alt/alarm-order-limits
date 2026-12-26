"""G31 (pre-registered 2026-12-23): Proposition 1(i) as a conditional certificate of logged order, given an offset bound B.
Usage: python3 G31_CERT.py <huawei root> <out.csv>"""
import sys, os, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import beta
U, OUT = sys.argv[1], sys.argv[2]; BS = [5, 10, 15, 30, 60, 120]
NETS = {'18V': ('18V_55N_Wireless', 600, 120.0), '24V': ('24V_439N_Microwave', 60, 3.0), '25V': ('25V_474N_Microwave', 60, 3.0)}
def lower(k, n): return 0.0 if k == 0 else beta.ppf(0.05, k, n - k + 1)
rows = []
for net, (name, gap, trd) in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False); K = len(D)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd]
    d = d.sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True)
    tp = f'{P}/Topology.npy'; grp = connected_components(csr_matrix(np.load(tp) > 0), directed=False)[1][d.device_id.values] if os.path.exists(tp) else np.zeros(len(d), int)
    ep = np.zeros(len(d), int); e0 = 0
    for g in np.unique(grp):
        idx = np.where(grp == g)[0]; lab = np.r_[0, np.cumsum(np.diff(d.start_timestamp.values[idx]) > gap)]; ep[idx] = lab + e0; e0 += lab.max() + 1
    d['ep'] = ep; F = d.groupby(['ep', 'alarm_id']).start_timestamp.min().unstack().reindex(columns=range(K)).values
    for B in BS:
        c_pf = c_cf = c_both = c_none = ntest = 0
        for c, e in zip(*np.where(D)):
            b = ~np.isnan(F[:, c]) & ~np.isnan(F[:, e]); l = F[b, e] - F[b, c]
            if (l != 0).sum() < 20: continue
            ntest += 1; up = lower(int((l > 2 * B).sum()), len(l)) > 0.05; dn = lower(int((l < -2 * B).sum()), len(l)) > 0.05
            c_both += up and dn; c_pf += up and not dn; c_cf += dn and not up; c_none += (not up) and (not dn)
        rows.append(dict(network=net, B=B, testable=ntest, parent_first=c_pf, child_first=c_cf, both=c_both, none=c_none)); print(rows[-1])
pd.DataFrame(rows).to_csv(OUT, index=False)
