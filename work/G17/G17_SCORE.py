"""G17: score OTH (sandbox), THP and SHP (server) on collapsed data against the reference DAG; apply D5/D6. Usage: python G17_SCORE.py"""
import os, glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
import os; B = os.environ.get('A2_COL', '../../data/col')   # collapsed datasets written by G17_PREP.py
ORIG = {'18V': dict(THP=0.5234, OTH_k=0.355, OTH_r=0.406), '24V': dict(THP=0.3519, OTH_k=0.306, OTH_r=0.328), '25V': dict(THP=0.2661, OTH_k=0.165, OTH_r=0.291), 'CSL4': dict(THP=0.2837, OTH_r=0.325), 'CSL6': dict(THP=0.0308, OTH_r=0.182)}
R = pd.DataFrame([json.loads(l) for l in open('G17_OTH_results.jsonl')])
def topk(S, k):
    K = len(S); s = S.astype(float).copy(); np.fill_diagonal(s, -np.inf); G = np.zeros(K * K, bool); G[np.argsort(-s.ravel())[:k]] = True; return G.reshape(K, K)
def gap_k(S):
    K = len(S); s = S.astype(float).copy(); np.fill_diagonal(s, 0); v = np.maximum(np.sort(s[~np.eye(K, dtype=bool)])[::-1], 1e-300); ks = np.arange(5, K * (K - 1) // 2 + 1); return int(ks[np.argmax(np.log(v[ks - 1] / v[ks]))])
def rev_edges(name):
    if name.startswith('CSL'):
        a = pd.read_csv(f'../G12/G12_audit_ds{name[3:]}.csv'); return a[a.status == 'reversed'][['cause', 'effect']].values
    full = {'18V': '18V_55N_Wireless', '24V': '24V_439N_Microwave', '25V': '25V_474N_Microwave'}[name]
    E = pd.read_csv('../PKG10_EDGE_LEVEL.csv'); E = E[(E.network == full) & (E.n_untied >= 20)].copy(); E['p'] = [binomtest(int(round(f * m)), int(m), 0.5).pvalue for f, m in zip(E.forward_share, E.n_untied)]
    return E[(E.forward_share < 0.5) & (E.p < 0.01)][['cause', 'effect']].values
rows = []
for tag in sorted(R.tag.unique()):
    sub = R[R.tag == tag]; on = sub[sub.offsets]
    if len(on) < 4 or (~sub.offsets).sum() < 1: continue
    name, rho = tag.split('_')[1], int(tag.split('_r')[1]); Q = f'{B}/{tag}/{tag}'; D = np.load(f'{Q}/DAG.npy').astype(bool); r = int(D.sum()); f1 = lambda G: 2 * (G & D).sum() / (G.sum() + D.sum())
    best = on.loc[on.heldout.idxmin()]; b = int(best.beta_inv_s); S = np.load(f'G17_alpha_{tag}_b{b}_off.npy').T; Sn = np.load(f'G17_alpha_{tag}_b{b}_nooff.npy').T; rev = rev_edges(name)
    row = dict(dataset=name, rho=rho, events=int(best.events), beta_inv_s=b, r=r, OTH_at_r=f1(topk(S, r)), OTH_nooff_at_r=f1(topk(Sn, r)), k_gap=gap_k(S), OTH_own_gap=f1(topk(S, gap_k(S))),
               n_rev=len(rev), dir_rev=float(np.mean([S[c, e] > S[e, c] for c, e in rev])) if len(rev) else np.nan, THP_orig=ORIG[name]['THP'], OTH_orig_at_r=ORIG[name]['OTH_r'])
    g = glob.glob(f'server/thp_graph_{tag}_full_hop*_delta0.1.npy')
    if g:
        T = np.load(g[0]).astype(bool); np.fill_diagonal(T, False); kT = int(T.sum()); Ss = np.load(f'server/score_SHP_{tag}.npy')
        row.update(THP_col=f1(T), k_THP_col=kT, OTH_at_kTHPcol=f1(topk(S, kT)), SHP_col_own=f1(Ss > 0), dir_rev_THP=float(np.mean([T[c, e] for c, e in rev])) if len(rev) else np.nan)
    rows.append(row)
X = pd.DataFrame(rows); X.to_csv('G17_results.csv', index=False); P = X[X.rho == 600]; Hn = P[P.dataset.isin(['18V', '24V', '25V'])]
wins = int(((Hn.OTH_at_kTHPcol >= Hn.THP_orig) & (Hn.OTH_at_kTHPcol >= Hn.THP_col)).sum())
md = ["# G17: collapsing repeated alarms (rho = 600 s primary)", "", P.round(3).to_markdown(index=False), "",
      f"D5: OTH on collapsed data at matched size >= THP original and >= THP collapsed on {wins}/{len(Hn)} Huawei networks -> **{'real-data claim' if wins >= 2 else 'no real-data claim'}**", "",
      "## Sensitivity (OTH only)", "", X[X.rho != 600].round(3).to_markdown(index=False)]
open('G17_COLLAPSE.md', 'w').write('\n'.join(md)); print('\n'.join(md))
