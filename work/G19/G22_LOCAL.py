import json, numpy as np, pandas as pd, sys
HU = sys.argv[1]; J = pd.DataFrame([json.loads(l) for l in open('G17/G17_OTH_results.jsonl')])
for n, full, kT, thp in (('24V', '24V_439N_Microwave', 79, 0.3519), ('25V', '25V_474N_Microwave', 70, 0.2661)):
    D = np.load(f'{HU}/{full}/{full}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False); K = len(D); tag = f'COL_{n}_r300'; on = J[(J.tag == tag) & J.offsets]; b = int(on.loc[on.heldout.idxmin()].beta_inv_s)
    S = np.load(f'G17/G17_alpha_{tag}_b{b}_off.npy').T.copy(); np.fill_diagonal(S, -np.inf); m = ~np.eye(K, dtype=bool); y = D[m]; s = S[m]; sel = np.zeros_like(y); sel[np.argsort(-s)[:kT]] = True
    print(n, 300, b, round(2 * int((sel & y).sum()) / (kT + int(D.sum())), 4), thp)
