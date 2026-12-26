"""G17: SHP (official code, commit ab5523b; decay 0.22, reg 0.3, BIC, dt 5 s) on one collapsed dataset. Usage: python G17_SHP.py <dataset dir> <SHP repo>"""
import sys, os, ast, json, numpy as np, pandas as pd
Q, REPO = sys.argv[1].rstrip('/'), sys.argv[2]; tag = os.path.basename(Q); m = json.load(open(f'{Q}/meta.json'))
src = open(f'{REPO}/SHP.py').read().replace('nx.from_numpy_matrix', 'nx.from_numpy_array'); tree = ast.parse(src)
tree.body = [x for x in tree.body if not (isinstance(x, ast.ImportFrom) and x.module == 'Generate_Hawkes_data_from_tick')
             and not (isinstance(x, ast.If) and 'name' in ast.dump(x.test)) and not (isinstance(x, ast.FunctionDef) and x.name == 'SHP_exp')]
ns = {}; exec(compile(tree, 'SHP.py', 'exec'), ns)
d = pd.read_csv(f'{Q}/Alarm.csv'); K = len(np.load(f'{Q}/DAG.npy'))
ev = pd.DataFrame({'seq_id': d.device_id.values, 'time_stamp': np.round(d.start_timestamp.values - m['t0']).astype('int64'), 'event_type': d.alarm_id.values})
mod = ns['SHP'](ev, decay=0.22, time_interval=5, penalty='BIC', seed=0, reg=0.3); L, alpha, mu = mod.Hill_Climb()
ids = np.asarray(mod.event_names).astype(int); S = np.zeros((K, K)); S[np.ix_(ids, ids)] = alpha; np.save(f'{Q}/score_SHP.npy', S); print(json.dumps({'dataset': tag, 'SHP_edges': int((S > 0).sum())}), flush=True)
