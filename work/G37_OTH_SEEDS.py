"""G37 (pre-registered 2026-12-25): OTH with offsets on the 18V training period under the random offsets of G36. Resumable.
Usage: python3 G37_OTH_SEEDS.py <huawei root> <B> <seed from> <seed to> <out.csv>"""
import sys, os, time, numpy as np, pandas as pd
_a = sys.argv; U, B, s0, s1, OUTF = _a[1], int(_a[2]), int(_a[3]), int(_a[4]), _a[5]; sys.argv = [_a[0], U, 'X', 'unused.csv', '--no-thp']
exec(open('G28_INJECT.py').read().split("rows = []")[0])
d, D, A, n_dev = load('18V_55N_Wireless', 120.0, False); K = len(D); N = neighbourhoods(A, False); rows = pd.read_csv(OUTF).to_dict('records') if os.path.exists(OUTF) else []
for seed in range(s0, s1 + 1):
    if any(r['B'] == B and r['seed'] == seed for r in rows): continue
    o = np.random.default_rng(seed).integers(-B, B + 1, K).astype(float); x = shifted(d, o); T = float(x.start_timestamp.max()) + 1.0; t1 = time.time()
    f1, dr, oh = oth_scores(x, D, N, n_dev, T, 38, True)
    rows.append(dict(B=B, seed=seed, OTH_F1=f1, OTH_dir=dr, secs=round(time.time() - t1))); pd.DataFrame(rows).to_csv(OUTF, index=False); print(rows[-1], flush=True)
