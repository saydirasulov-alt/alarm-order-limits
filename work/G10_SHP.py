"""G10 (pre-registered): SHP baseline (Qiao et al., IJCAI 2023), official code, commit ab5523b. Not redistributed.
Usage: python3 G10_SHP.py <huawei root> <SHP repo dir> <network> <time_interval>"""
import sys, ast, json, time, numpy as np, pandas as pd, networkx as nx
from G10_common import NETS, load, evaluate
U, REPO, name, dt = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
src = open(f'{REPO}/SHP.py').read().replace('nx.from_numpy_matrix', 'nx.from_numpy_array')
tree = ast.parse(src)   # keep everything except the tick-based data-generator import and the __main__ demo
tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'Generate_Hawkes_data_from_tick')
             and not (isinstance(n, ast.If) and 'name' in ast.dump(n.test)) and not (isinstance(n, ast.FunctionDef) and n.name == 'SHP_exp')]
ns = {}; exec(compile(tree, 'SHP.py', 'exec'), ns); SHP = ns['SHP']
D, d = load(U, name); K = len(D)
ev = d[['device_id', 't', 'alarm_id']].copy(); ev['t'] = ev.t.round().astype('int64'); ev.columns = ['seq_id', 'time_stamp', 'event_type']
t1 = time.time()
m = SHP(ev, decay=0.22, time_interval=int(dt), penalty='BIC', seed=0, reg=0.3)
L, alpha, mu = m.Hill_Climb()
ids = np.asarray(m.event_names).astype(int)                      # SHP indexes types by sorted category code
A = np.zeros((K, K)); A[np.ix_(ids, ids)] = alpha                # alpha[j, i] = effect of j on i  ->  score of edge j->i
G = A > 0
r = evaluate(A, D, name, graph=G); r.update(method='SHP', time_interval=dt, secs=round(time.time() - t1), loglik=float(L))
np.save(f'G10_SHP_alpha_{name}_dt{int(dt)}.npy', A)
print(json.dumps(r), flush=True)
with open('G10_SHP_results.jsonl', 'a') as f: f.write(json.dumps(r) + '\n')
