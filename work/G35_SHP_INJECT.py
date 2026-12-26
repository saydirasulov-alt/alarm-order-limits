"""G35 (pre-registered 2026-12-23): SHP (official code, not redistributed; settings of G10) under injected per-type offsets on the three Huawei training periods. Resumable.
Usage: python3 G35_SHP_INJECT.py <huawei root> <SHP repo dir> <out.csv>"""
import sys, os, ast, time, numpy as np, pandas as pd, networkx as nx
U, REPO, OUTF = sys.argv[1], sys.argv[2], sys.argv[3]
NETS = {'18V_55N_Wireless': 120.0, '24V_439N_Microwave': 3.0, '25V_474N_Microwave': 3.0}
src = open(f'{REPO}/SHP.py').read().replace('nx.from_numpy_matrix', 'nx.from_numpy_array'); tree = ast.parse(src)
tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'Generate_Hawkes_data_from_tick')
             and not (isinstance(n, ast.If) and 'name' in ast.dump(n.test)) and not (isinstance(n, ast.FunctionDef) and n.name == 'SHP_exp')]
ns = {}; exec(compile(tree, 'SHP.py', 'exec'), ns); SHP = ns['SHP']
CONDS = [('none', 0, 0)] + [('constructed', B, 0) for B in (10, 30, 120)] + [('aligned', B, 0) for B in (30, 120)] + [('random', B, s) for B in (30, 120) for s in range(400, 405)]
rows = pd.read_csv(OUTF).to_dict('records') if os.path.exists(OUTF) else []
for name, trd in NETS.items():
    P = f'{U}/{name}/{name}'; D = np.load(f'{P}/DAG.npy', allow_pickle=False).astype(bool); np.fill_diagonal(D, False); K = len(D)
    d = pd.read_csv(f'{P}/Alarm.csv'); t0 = d.start_timestamp.min(); d = d[(d.start_timestamp - t0) / 86400 < trd].copy(); d['t'] = (d.start_timestamp - t0).astype(float)
    tau = np.zeros(K, int)
    for _ in range(K):
        for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
    Dm = tau.max()
    for kind, B, seed in CONDS:
        if any(r['network'] == name[:3] and r['kind'] == kind and r['B'] == B and r['seed'] == seed for r in rows): continue
        o = np.zeros(K) if kind == 'none' else (np.random.default_rng(seed).integers(-B, B + 1, K).astype(float) if kind == 'random' else np.round(B * ((Dm - tau) if kind == 'constructed' else tau) / Dm).astype(float))
        x = d.copy(); x['t'] = x.t + o[x.alarm_id.values]; x['t'] -= x.t.min()
        ev = x[['device_id', 't', 'alarm_id']].copy(); ev['t'] = ev.t.round().astype('int64'); ev.columns = ['seq_id', 'time_stamp', 'event_type']
        t1 = time.time(); m = SHP(ev, decay=0.22, time_interval=5, penalty='BIC', seed=0, reg=0.3); L, alpha, mu = m.Hill_Climb()
        ids = np.asarray(m.event_names).astype(int); Al = np.zeros((K, K)); Al[np.ix_(ids, ids)] = alpha; G = Al > 0; np.fill_diagonal(G, False)
        tp = int((G & D).sum()); wrong = int((G.T & D & ~G).sum())
        rows.append(dict(network=name[:3], kind=kind, B=B, seed=seed, SHP_edges=int(G.sum()), SHP_F1=2 * tp / (int(G.sum()) + int(D.sum())), SHP_dir=tp / max(tp + wrong, 1), secs=round(time.time() - t1)))
        pd.DataFrame(rows).to_csv(OUTF, index=False); print(rows[-1], flush=True)
