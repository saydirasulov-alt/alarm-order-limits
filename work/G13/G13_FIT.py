"""G13 (pre-registered): fit OTH (as in G8c: offsets on, default settings), pooled NPHC (H = 300 s) and SHP (dt 5 s) on one simulated dataset
written by G13_SIM.py; THP is run separately with THP_LEARN.py (full mode). Usage: python G13_FIT.py <dataset dir> <SHP repo>"""
import sys, os, ast, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from OTH import fit, neighbourhoods; from NPHC import cumulants, fit as nphc_fit
Q, REPO = sys.argv[1].rstrip('/'), sys.argv[2]; tag = os.path.basename(Q)
d = pd.read_csv(f'{Q}/Alarm.csv'); D = np.load(f'{Q}/DAG.npy', allow_pickle=False).astype(bool); K = len(D)
A = np.load(f'{Q}/Topology.npy', allow_pickle=False) > 0; n = len(A); N = neighbourhoods(A, True); T = 3 * 86400.0
t = d.start_timestamp.values.astype(float); a = d.alarm_id.values; u = d.device_id.values
out = {}
al, o, f, npairs = fit(t, a, u, N, n, K, T, True); out['OTH'] = al.T; np.save(f'{Q}/score_OTH.npy', out['OTH'])
present = sorted(int(x) for x in np.unique(a)); seqs = [np.sort(t[a == x]) for x in present]
Lam, C, Kc = cumulants(seqs, T, 300.0); Gp, _ = nphc_fit(Lam, C, Kc); G = np.zeros((K, K)); ix = np.array(present); G[np.ix_(ix, ix)] = Gp; out['NPHC'] = np.clip(G.T, 0, None); np.save(f'{Q}/score_NPHC.npy', out['NPHC'])
if os.environ.get('G13_SKIP_SHP'): print(json.dumps({'dataset': tag, 'done': list(out)})); sys.exit(0)
src = open(f'{REPO}/SHP.py').read().replace('nx.from_numpy_matrix', 'nx.from_numpy_array'); tree = ast.parse(src)
tree.body = [x for x in tree.body if not (isinstance(x, ast.ImportFrom) and x.module == 'Generate_Hawkes_data_from_tick')
             and not (isinstance(x, ast.If) and 'name' in ast.dump(x.test)) and not (isinstance(x, ast.FunctionDef) and x.name == 'SHP_exp')]
ns = {}; exec(compile(tree, 'SHP.py', 'exec'), ns)
ev = pd.DataFrame({'seq_id': u, 'time_stamp': np.round(t).astype('int64'), 'event_type': a})
m = ns['SHP'](ev, decay=0.22, time_interval=5, penalty='BIC', seed=0, reg=0.3); L, alpha, mu = m.Hill_Climb()
ids = np.asarray(m.event_names).astype(int); S = np.zeros((K, K)); S[np.ix_(ids, ids)] = alpha; out['SHP'] = S
for k, v in out.items(): np.save(f'{Q}/score_{k}.npy', v)
print(json.dumps({'dataset': tag, 'done': list(out)}), flush=True)
