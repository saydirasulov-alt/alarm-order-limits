"""G12 (pre-registered): SHP (official code, commit ab5523b; decay 0.22, reg 0.3, BIC, dt 5 s) on the CSL datasets, fitting half. Usage: python G12_SHP.py <SHP repo> <k>"""
import sys, ast, json, time, numpy as np, pandas as pd
from G12_common import load, evaluate
REPO, k = sys.argv[1], int(sys.argv[2])
src = open(f'{REPO}/SHP.py').read().replace('nx.from_numpy_matrix', 'nx.from_numpy_array'); tree = ast.parse(src)
tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'Generate_Hawkes_data_from_tick')
             and not (isinstance(n, ast.If) and 'name' in ast.dump(n.test)) and not (isinstance(n, ast.FunctionDef) and n.name == 'SHP_exp')]
ns = {}; exec(compile(tree, 'SHP.py', 'exec'), ns); SHP = ns['SHP']
D, d, P = load(k); K = len(D); A = pd.read_csv(f'G12_audit_ds{k}.csv')
ev = d[['device_id', 't', 'alarm_id']].copy(); ev['t'] = ev.t.round().astype('int64'); ev.columns = ['seq_id', 'time_stamp', 'event_type']
t1 = time.time(); m = SHP(ev, decay=0.22, time_interval=5, penalty='BIC', seed=0, reg=0.3); L, alpha, mu = m.Hill_Climb()
ids = np.asarray(m.event_names).astype(int); Al = np.zeros((K, K)); Al[np.ix_(ids, ids)] = alpha; np.save(f'G12_SHP_alpha_ds{k}.npy', Al)
r = evaluate(Al, D, A, graph=Al > 0); r.update(dataset=k, method='SHP', secs=round(time.time() - t1))
print(json.dumps(r), flush=True); open('G12_SHP_results.jsonl', 'a').write(json.dumps(r) + '\n')
