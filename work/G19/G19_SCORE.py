"""Score G19 (multi-start, extended grid), G20 (swapped split) and G22 (rho sensitivity) from the server results. Usage: python G19_SCORE.py <server dir> <G11_results.csv> <huawei root>"""
import sys, json, glob, numpy as np, pandas as pd
SV, G11, HU = sys.argv[1:4]; G = f'{SV}/code/G19'; THP = {'18V': 0.5234, '24V': 0.3519, '25V': 0.2661}; KT = {'18V': 38, '24V': 79, '25V': 70}
FULL = {'18V': '18V_55N_Wireless', '24V': '24V_439N_Microwave', '25V': '25V_474N_Microwave'}
def dag(n): D = np.load(f'{HU}/{FULL[n]}/{FULL[n]}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False); return D
def f1k(al, D, k):
    K = len(D); S = al.T.copy(); np.fill_diagonal(S, -np.inf); m = ~np.eye(K, dtype=bool); y = D[m]; s = S[m]; sel = np.zeros_like(y); sel[np.argsort(-s)[:k]] = True; return 2 * int((sel & y).sum()) / (k + int(D.sum()))
def top(al, k): K = len(al); S = al.T.copy(); np.fill_diagonal(S, -np.inf); return set(np.argsort(-S.ravel())[:k])
md = []
# ---- G19
R = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(f'{G}/G19_*.jsonl')) for l in open(f)]); R.to_csv('G19_results.csv', index=False); g11 = pd.read_csv(G11); g11 = g11[g11.offsets]; rows = []; ok = True
for n in ('18V', '24V', '25V'):
    r = R[R.network == n]; sd = r[r.label.str.startswith('seed')]; s6 = r[r.label == 'steps6000'].iloc[0]; s0 = r[r.label == 'seed0'].iloc[0]
    ext = r[r.label.str.startswith('beta')][['beta_inv_s', 'l1', 'heldout', 'F1_at_kTHP']]; old = g11[g11.network == FULL[n]][['beta_inv_s', 'l1', 'heldout_nll', 'F1_at_kTHP']].rename(columns={'heldout_nll': 'heldout'})
    allc = pd.concat([old[np.isclose(old.l1, s0.l1)], ext], ignore_index=True); sel = allc.loc[allc.heldout.idxmin()]
    A = [np.load(f'{G}/G19_alpha_{n}_seed{i}.npy') for i in range(5)]; jac = [len(top(A[i], KT[n]) & top(A[j], KT[n])) / len(top(A[i], KT[n]) | top(A[j], KT[n])) for i in range(5) for j in range(i)]
    mx = max(sd.F1_at_kTHP.max(), s6.F1_at_kTHP, sel.F1_at_kTHP); ok &= mx < THP[n]
    rows.append(dict(network=n, THP=THP[n], seeds_F1_min=sd.F1_at_kTHP.min(), seeds_F1_max=sd.F1_at_kTHP.max(), seeds_F1_sd=sd.F1_at_kTHP.std(), obj_min=sd.objective.min(), obj_max=sd.objective.max(), topk_jaccard_mean=np.mean(jac),
                     steps6000_F1=s6.F1_at_kTHP, obj_3000=s0.objective, obj_6000=s6.objective, ext_selected_beta_inv=int(sel.beta_inv_s), ext_selected_F1=sel.F1_at_kTHP, ext_best_F1=ext.F1_at_kTHP.max(), seeds_F1_at_r_max=sd.F1_at_r.max()))
T19 = pd.DataFrame(rows); md += ['# G19: OTH optimisation robustness', '', T19.round(4).T.to_markdown(), '', f"D8: all starts, the 6000-step fit and the extended-grid selection below converged THP on every network -> **{'robust to optimisation' if ok else 'OPTIMISATION-DEPENDENT'}**", '', '## all fits', '', R.drop(columns=['pairs']).round(4).to_markdown(index=False), '']
# ---- G20
rows = []; w = 0
for n in ('18V', '24V', '25V'):
    D = dag(n); r = int(D.sum()); T = np.load(glob.glob(f'{G}/thp_graph_SWAP_{n}_full_*.npy')[0]).astype(bool); np.fill_diagonal(T, False); kT = int(T.sum()); thp = 2 * int((T & D).sum()) / (kT + r)
    J = pd.DataFrame([json.loads(l) for l in open(f'{G}/OTH_SWAP_{n}.jsonl')]); on = J[J.offsets]; b = int(on.loc[on.heldout.idxmin()].beta_inv_s)
    al = np.load(f'{G}/OTH_alpha_SWAP_{n}_b{b}_off.npy'); no = np.load(f'{G}/OTH_alpha_SWAP_{n}_b{b}_nooff.npy'); o = f1k(al, D, kT); w += o < thp
    rows.append(dict(network=n, THP_split1=THP[n], k_THP_split1=KT[n], THP_split2=thp, k_THP_split2=kT, OTH_beta_inv=b, OTH_at_kTHP=o, OTH_nooff_at_kTHP=f1k(no, D, kT), OTH_at_r=f1k(al, D, r), OTH_oracle_beta_at_kTHP=max(f1k(np.load(f'{G}/OTH_alpha_SWAP_{n}_b{x}_off.npy'), D, kT) for x in (30, 60, 120, 300))))
T20 = pd.DataFrame(rows); T20.to_csv('G20_results.csv', index=False); md += ['# G20: swapped temporal split (train on the second period)', '', T20.round(4).to_markdown(index=False), '', f"D9: OTH at k_THP below THP on {w}/3 networks -> **{'replicated on the second split' if w >= 2 else 'NOT replicated'}**", '']
# ---- G22
rows = []; ok = True
for f in sorted(glob.glob(f'{G}/OTH_COL_*.jsonl')):
    J = pd.DataFrame([json.loads(l) for l in open(f)]); tag = J.tag.iloc[0]; n = tag.split('_')[1]; rho = int(tag.split('_r')[1]); D = dag(n); r = int(D.sum()); on = J[J.offsets]; b = int(on.loc[on.heldout.idxmin()].beta_inv_s)
    al = np.load(f'{G}/OTH_alpha_{tag}_b{b}_off.npy'); o = f1k(al, D, KT[n]); ok &= o < THP[n]
    rows.append(dict(network=n, rho=rho, events=int(J.events.iloc[0]), beta_inv=b, THP_orig=THP[n], OTH_at_kTHPorig=o, OTH_at_r=f1k(al, D, r), OTH_nooff_at_r=f1k(np.load(f'{G}/OTH_alpha_{tag}_b{b}_nooff.npy'), D, r)))
T22 = pd.DataFrame(rows).sort_values(['network', 'rho']); T22.to_csv('G22_results.csv', index=False)
md += ['# G22: rho sensitivity of G17 (server fits; 24V/25V at 300 s are in G17_COLLAPSE.md)', '', T22.round(4).to_markdown(index=False), '', f"D11 (server cells): OTH at original k_THP below original THP in every cell -> **{'yes' if ok else 'NO'}**"]
open('G19_ROBUST.md', 'w').write('\n'.join(md)); print('\n'.join(md))
