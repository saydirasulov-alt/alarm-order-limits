"""Single THP/TTPM protocol (2026-10-16). Learns a graph only; root-cause evaluation is done ONLY by E1_CANONICAL.py on
its frozen manifests. Supersedes ext_thp.py and ttpm_repro.py.

Modes:
  full     - learn on ALL alarms; report graph precision/recall/F1 against the expert DAG.
             Use this to try to reproduce the published gcastle-hub F1 (18V 0.5765, 24V 0.3719, 25V 0.3387).
  holdout  - learn ONLY on alarms whose start time is before train_days. Every alarm is cut at that time, so episodes
             crossing the boundary contribute only their training part, and no test-period alarm is ever seen.
             The saved graph is then passed to E1_CANONICAL.py.
Every run writes thp_graph_<dataset>_<mode>_hop<h>_delta<d>.npy plus a one-line JSON log of its settings.
Checkpoint/resume (added 2026-10-16): after every outer hill-climbing iteration the full search state
(iteration number, current edge matrix, likelihood, EM result) is written to thp_ckpt_<tag>.pkl together with a fingerprint
of the input data and settings. If the run is killed, starting the same command again resumes from the last completed
iteration. An interrupted iteration is simply redone; the search is deterministic, so the final graph is identical to an
uninterrupted run (verified on 18V by TEST_THP_RESUME.sh). The interim graph of each completed iteration is also saved,
as thp_graph_<tag>_iterNN.npy. The search itself is a line-by-line copy of gcastle 1.0.4 TTPM._hill_climb; only the I/O
is added.
Usage: python3 THP_LEARN.py <Alarm.csv> <DAG.npy> <Topology.npy|none> <full|holdout> <train_days> <max_hop> <delta> [epsilon=1] [max_iter=20] [penalty=BIC] [--stop-after N]"""
import sys, os, json, time, pickle, hashlib, logging, importlib.util as iu, numpy as np, pandas as pd, castle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from alarm_index import mapping_record
sp = iu.spec_from_file_location("ttpm_mod", os.path.join(os.path.dirname(castle.__file__), "algorithms", "ttpm", "ttpm.py"))
mod = iu.module_from_spec(sp); sp.loader.exec_module(mod); TTPM = mod.TTPM          # avoids castle.algorithms __init__ (needs torch)
csv, dagp, topp, mode, trd, hop, delta = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
STOP = None
if '--stop-after' in sys.argv:
    k = sys.argv.index('--stop-after'); STOP = int(sys.argv[k + 1]); del sys.argv[k:k + 2]   # test hook: simulate a crash
eps = int(sys.argv[8]) if len(sys.argv) > 8 else 1; it = int(sys.argv[9]) if len(sys.argv) > 9 else 20
PEN = sys.argv[10] if len(sys.argv) > 10 else 'BIC'; assert PEN in ('BIC', 'AIC')
assert mode in ('full', 'holdout')
name = csv.replace('\\', '/').split('/')[-2]
d = pd.read_csv(csv); G = np.load(dagp).astype(bool); K = len(G)
n = int(d.device_id.max()) + 1; T = np.load(topp) if topp != 'none' else np.zeros((n, n))
if mode == 'holdout':
    day = (d.start_timestamp - d.start_timestamp.min()) / 86400
    d = d[day < trd]
    assert ((d.start_timestamp - pd.read_csv(csv).start_timestamp.min()) / 86400 < trd).all()
tag = f"{name}_{mode}_hop{hop}_delta{delta:g}" + ("" if PEN == "BIC" else f"_{PEN}")
X = pd.DataFrame({'event': d.alarm_id.values, 'timestamp': d.start_timestamp.values.astype(float), 'node': d.device_id.values})
def _fp(with_it):
    core = [mode, trd, hop, delta, eps] + ([it_legacy] if with_it else []) + [castle.__version__] + ([] if PEN == 'BIC' else [PEN])
    return hashlib.sha256(pd.util.hash_pandas_object(X, index=False).values.tobytes() + T.tobytes() + json.dumps(core).encode()).hexdigest()
# The search path does not depend on max_iter (it only caps the number of outer iterations), so the fingerprint excludes it
# and a run can be EXTENDED to more iterations from its checkpoint. Checkpoints written before this change used a fingerprint
# that included max_iter = 20; they are accepted as the same search.
it_legacy = 20
FP = _fp(False); FP_LEGACY = _fp(True)
CK = f"thp_ckpt_{tag}.pkl"
class StopRun(Exception): pass
class TTPMckpt(TTPM):
    def _hill_climb(self):
        # --- verbatim gcastle 1.0.4 logic, plus checkpoint I/O between outer iterations ---
        self._get_effect_tensor_decays()
        start = 0
        if os.path.exists(CK):
            st = pickle.load(open(CK, 'rb'))
            assert st['fingerprint'] in (FP, FP_LEGACY), 'checkpoint belongs to different data or settings; delete it'
            edge_mat, result, l_ret, start = st['edge_mat'], st['result'], st['l_ret'], st['next_iter']
            if st.get('done'): return result, edge_mat
            print(f"resuming from iteration {start}", flush=True)
        else:
            edge_mat = np.eye(self._N, self._N)
            edge_mat[self.priori_knowledge.matrix == 1] = 1
            result = self._em(edge_mat)
            l_ret = result[0]
        for num_iter in range(start, self._max_iter):
            logging.info('[iter {}]: likelihood_score = {}'.format(num_iter, l_ret))
            stop_tag = True
            for new_edge_mat in list(self._one_step_change_iterator(edge_mat)):
                new_result = self._em(new_edge_mat)
                new_l = new_result[0]
                if new_l > l_ret:
                    result = new_result; l_ret = new_l; stop_tag = False; edge_mat = new_edge_mat
            pickle.dump(dict(fingerprint=FP, edge_mat=edge_mat, result=result, l_ret=l_ret, next_iter=num_iter + 1, done=stop_tag),
                        open(CK + '.tmp', 'wb')); os.replace(CK + '.tmp', CK)
            np.save(f"thp_graph_{tag}_iter{num_iter:02d}.npy", edge_mat)
            if stop_tag: return result, edge_mat
            if STOP is not None and num_iter + 1 >= STOP: raise StopRun(f"stopped after iteration {num_iter} (test hook)")
        return result, edge_mat
t0 = time.time()
m = TTPMckpt(T, delta=delta, epsilon=eps, max_hop=hop, max_iter=it, penalty=PEN)
try:
    m.learn(X.copy())
except StopRun as e:
    print(str(e)); sys.exit(3)
C = m.causal_matrix
L = pd.DataFrame(np.asarray(C), index=[int(float(i)) for i in C.index], columns=[int(float(c)) for c in C.columns]) \
      .reindex(index=range(K), columns=range(K), fill_value=0).values.astype(bool)
np.fill_diagonal(L, False)
tp = int((L & G).sum()); p = tp / max(L.sum(), 1); r = tp / G.sum(); f1 = 2 * p * r / max(p + r, 1e-9)
np.save(f"thp_graph_{tag}.npy", L)
MAP = mapping_record(d.alarm_id.values, G.shape, learner_labels=list(C.index)); assert list(C.index) == list(C.columns)
open(f"thp_index_{tag}.json", 'w').write(json.dumps(MAP))
_st = pickle.load(open(CK, 'rb'))
log = dict(dataset=name, mode=mode, converged=bool(_st['done']), max_iter_reached=bool(not _st['done'] and _st['next_iter'] >= it),
           final_iteration=int(_st['next_iter']) - 1, iterations_run=int(_st['next_iter']), train_days=trd if mode == 'holdout' else None, n_alarms=len(d), max_hop=hop, delta=delta,
           epsilon=eps, max_iter=it, penalty=PEN, edges=int(L.sum()), tp=tp, precision=round(p, 4), recall=round(r, 4),
           f1=round(f1, 4), seconds=round(time.time() - t0), gcastle=castle.__version__, pandas=pd.__version__, numpy=np.__version__, index_map_sha256=MAP['canonical_sha256'])
open(f"thp_log_{tag}.json", 'w').write(json.dumps(log)); print(json.dumps(log))
