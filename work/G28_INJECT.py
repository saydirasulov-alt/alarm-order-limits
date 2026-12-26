"""G28 (pre-registered 2026-12-23 in A2_PROTOCOL.md): known per-type offsets injected into the real logs.
Usage: python3 G28_INJECT.py <huawei root> <A|B> <out.csv> [--only-thp|--no-thp]"""
import sys, os, time, importlib.util as iu, numpy as np, pandas as pd
from scipy.stats import binomtest
from OTH import fit, neighbourhoods
U, PART, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; NO_THP = '--no-thp' in sys.argv
def ttpm_class():
    import castle
    sp = iu.spec_from_file_location("ttpm_mod", os.path.join(os.path.dirname(castle.__file__), "algorithms", "ttpm", "ttpm.py"))
    mod = iu.module_from_spec(sp); sp.loader.exec_module(mod); return mod.TTPM
def tau_of(D):
    K = len(D); tau = np.zeros(K, int)
    for _ in range(K):
        for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
    return tau
def order_check(d, D, gap, edges=None):
    d = d.sort_values(['start_timestamp', 'alarm_id', 'device_id'], kind='mergesort').reset_index(drop=True); K = len(D)
    ep = np.r_[0, np.cumsum(np.diff(d.start_timestamp.values) > gap)]; d['ep'] = ep
    F = d.groupby(['ep', 'alarm_id']).start_timestamp.min().unstack().reindex(columns=range(K)).values; out = {}
    for c, e in (edges if edges is not None else zip(*np.where(D))):
        both = ~np.isnan(F[:, c]) & ~np.isnan(F[:, e]); pf = int((F[both, c] < F[both, e]).sum()); cf = int((F[both, c] > F[both, e]).sum())
        if pf + cf < 20: out[(int(c), int(e))] = 'not testable'; continue
        p = binomtest(pf, pf + cf, 0.5).pvalue; out[(int(c), int(e))] = ('parent first' if pf > cf else 'child first') if p < 0.01 else 'no reliable order'
    return out
def oth_scores(d, D, N, n_dev, T, k, offs):
    al, o, f, npairs = fit(d.start_timestamp.values.astype(float), d.alarm_id.values, d.device_id.values, N, n_dev, len(D), T, offsets=offs)
    K = len(D); S = al.T.copy(); np.fill_diagonal(S, -np.inf); m = ~np.eye(K, dtype=bool); y = D[m]; s = S[m]; sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True
    return 2 * int((sel & y).sum()) / (k + int(D.sum())), float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))])), np.asarray(o)
def load(name, trd, topo):
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy').astype(bool); np.fill_diagonal(D, False)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); n_dev = int(d.device_id.max()) + 1
    d = d[(d.start_timestamp - t0) / 86400 < trd].copy(); d['start_timestamp'] = d.start_timestamp - t0
    A = np.load(f'{P}/Topology.npy') > 0 if topo else np.zeros((n_dev, n_dev), bool)
    return d, D, A, n_dev
def shifted(d, o):
    x = d.copy(); x['start_timestamp'] = x.start_timestamp + o[x.alarm_id.values]; x['start_timestamp'] -= x.start_timestamp.min(); return x
rows = []
def run(name, short, trd, topo, gap, k, conds, thp):
    d, D, A, n_dev = load(name, trd, topo); K = len(D); N = neighbourhoods(A, topo); tau = tau_of(D); Dm = tau.max()
    base = order_check(d, D, gap); test = [e for e, v in base.items() if v != 'not testable']; o_base = None
    for kind, B, seed in conds:
        if kind == 'none': o = np.zeros(K)
        elif kind == 'random': o = np.random.default_rng(seed).integers(-B, B + 1, K).astype(float)
        else: o = np.round(B * (Dm - tau) / Dm).astype(float)
        x = shifted(d, o); T = float(x.start_timestamp.max()) + 1.0; v = order_check(x, D, gap, test)
        r = dict(network=short, kind=kind, B=B, seed=seed, testable_base=len(test), parent_first=sum(a == 'parent first' for a in v.values()), child_first=sum(a == 'child first' for a in v.values()))
        f1, da, oh = oth_scores(x, D, N, n_dev, T, k, True); f0, d0 = (np.nan, np.nan) if PART == 'B' else oth_scores(x, D, N, n_dev, T, k, False)[:2]
        if kind == 'none': o_base = oh
        a = o - o.mean(); b = (oh - o_base) - (oh - o_base).mean()
        r.update(OTH_F1=f1, OTH_dir=da, OTHno_F1=f0, OTHno_dir=d0, off_r=float(np.corrcoef(a, b)[0, 1]) if kind != 'none' else np.nan, off_rmse=float(np.sqrt(np.mean((a - b) ** 2))))
        if thp:
            t1 = time.time(); X = pd.DataFrame({'event': x.alarm_id.values, 'timestamp': x.start_timestamp.values.astype(float), 'node': x.device_id.values})
            m = ttpm_class()(A.astype(float), delta=0.1, epsilon=1, max_hop=0, penalty='BIC', max_iter=300); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
            tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum())
            r.update(THP_edges=int(G.sum()), THP_F1=2 * tp / (int(G.sum()) + int(D.sum())), THP_dir=tp / max(tp + wrong, 1), THP_secs=round(time.time() - t1))
        rows.append(r); print(r, flush=True); pd.DataFrame(rows).to_csv(OUT, index=False)
if PART == 'A':
    conds = [('none', 0, 0)] + [('constructed', B, 0) for B in (30, 120, 600)] + [('random', B, s) for B in (30, 120, 600) for s in range(400, 405)]
    run('18V_55N_Wireless', '18V', 120.0, False, 600, 38, conds, not NO_THP)
else:
    conds = [('none', 0, 0)] + [('random', B, s) for B in (30, 120) for s in range(400, 403)]
    ONLY = sys.argv[sys.argv.index('--net') + 1] if '--net' in sys.argv else None
    for name, short, k in (('24V_439N_Microwave', '24V', 79), ('25V_474N_Microwave', '25V', 70)):
        if ONLY in (None, short): run(name, short, 3.0, True, 60, k, conds, False)
