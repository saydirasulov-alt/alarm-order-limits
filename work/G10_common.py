"""Shared loading and scoring for G10 baselines (same training periods, k_THP and reversed-edge list as G5)."""
import numpy as np, pandas as pd
from scipy.stats import binomtest
NETS = {'18V_55N_Wireless': (120.0, 38, 0.5234), '24V_439N_Microwave': (3.0, 79, 0.3519), '25V_474N_Microwave': (3.0, 70, 0.2661)}
def load(U, name):
    trd = NETS[name][0]; P = f'{U}/{name}/{name}'
    D = np.load(f'{P}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd].copy()
    d['t'] = (d.start_timestamp - t0).astype(float); return D, d
def reversed_edges(name):
    E = pd.read_csv('PKG10_EDGE_LEVEL.csv'); E = E[(E.network == name) & (E.n_untied >= 20)].copy()
    E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
    return E[(E.forward_share < 0.5) & (E.p < 0.01)][['cause', 'effect']].values
def evaluate(S, D, name, graph=None):
    """S[c, e] = score of edge c->e (higher = stronger, <= 0 = not proposed); graph = method's own binary output (c->e)."""
    K = len(D); S = S.astype(float).copy(); np.fill_diagonal(S, 0.0); k = NETS[name][1]; NT = int(D.sum())
    s = S[~np.eye(K, dtype=bool)]; y = D[~np.eye(K, dtype=bool)]
    pos = np.where(s > 0)[0]; sel = pos[np.argsort(-s[pos])][:k]
    tp = int(y[sel].sum()); f1k = 2 * tp / (len(sel) + NT) if len(sel) + NT else 0.0
    out = dict(network=name, THP_F1=NETS[name][2], k_THP=k, n_scored=len(pos), F1_at_kTHP=f1k, TP_at_kTHP=tp)
    if graph is not None:
        g = graph.astype(bool).copy(); np.fill_diagonal(g, False); tpg = int((g & D).sum())
        out.update(own_edges=int(g.sum()), own_F1=2 * tpg / (int(g.sum()) + NT), own_TP=tpg)
    out['dir_acc_all'] = float(np.mean([S[c, e] > S[e, c] for c, e in zip(*np.where(D))]))
    rev = reversed_edges(name); out['n_rev'] = len(rev)
    out['dir_acc_reversed_order'] = float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan
    return out
