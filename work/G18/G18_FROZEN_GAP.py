"""G18: frozen G16 gap rule on the eight G13 simulated logs. Usage: python G18_FROZEN_GAP.py <g13sim dir with DAG_gen> <dir with score_OTH> <THP graph dir>"""
import sys, os, glob, numpy as np, pandas as pd
GEN, SC, THPD = sys.argv[1:4]; rows = []
def f1(G, X): return 2 * (G & X).sum() / (G.sum() + X.sum())
for Q in sorted(glob.glob(f'{GEN}/SIM_*/SIM_*')):
    tag = os.path.basename(Q); Dg = np.load(f'{Q}/DAG_gen.npy').astype(bool); K = len(Dg); r = int(Dg.sum())
    S = np.load(f'{SC}/{tag}/{tag}/score_OTH.npy').astype(float); np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S.ravel()); s = np.sort(S.ravel())[::-1][:K * (K - 1)]; s = np.maximum(s, 1e-300)
    ks = np.arange(5, K * (K - 1) // 2 + 1); khat = int(ks[np.argmax(np.log(s[ks - 1] / s[ks]))])
    G = np.zeros(K * K, bool); G[order[:khat]] = True; G = G.reshape(K, K)
    T = np.load(glob.glob(f'{THPD}/thp_graph_{tag}_full_hop1_delta0.1.npy')[0]).astype(bool); np.fill_diagonal(T, False)
    rows.append(dict(log=tag, r=r, k_hat=khat, rel_err=abs(khat - r) / r, k_THP=int(T.sum()), OTH_own=f1(G, Dg), THP_own=f1(T, Dg)))
R = pd.DataFrame(rows); R.to_csv('G18/G18_results.csv', index=False)
a = int((R.rel_err <= 0.10).sum()); b = int((R.OTH_own >= R.THP_own).sum()); ok = a >= 6 and b >= 6
open('G18/G18_FROZEN.md', 'w').write("# G18: frozen gap rule on held-out simulated logs\n\n" + R.round(3).to_markdown(index=False) + f"\n\nD7: size within 10% on {a}/8; OTH own >= THP own on {b}/8 -> **{'validated on model-matched simulated logs' if ok else 'not validated'}**\n")
print(open('G18/G18_FROZEN.md').read())
