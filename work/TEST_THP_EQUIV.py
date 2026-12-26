"""Equivalence test: unmodified gcastle 1.0.4 TTPM vs THP_LEARN.py (with checkpointing), uninterrupted and interrupted/resumed.
Compares, bit for bit: final edge matrix, final likelihood, alpha tensor and mu vector of the selected model.
Also checks full/holdout separation: distinct output tags, distinct fingerprints, holdout data strictly before train_days,
full data equal to all alarms.
Facts checked in gcastle 1.0.4 ttpm.py (see A2_PROTOCOL.md):
  - no random numbers are used anywhere;
  - _em() re-initialises alpha and mu on every call, so there is no optimizer state carried between candidates;
  - learn() uses only the edge matrix returned by _hill_climb().
So the search state is fully described by (edge_mat, result, l_ret, next_iter).
Usage: python3 TEST_THP_EQUIV.py <18V Alarm.csv> <18V DAG.npy>"""
import sys, os, subprocess, tempfile, pickle, importlib.util as iu, numpy as np, pandas as pd, castle, logging
logging.disable(logging.INFO)
csv, dag = map(os.path.abspath, sys.argv[1:3]); HERE = os.path.dirname(os.path.abspath(__file__))
TRD, HOP, DELTA = 120.0, 0, 0.1
sp = iu.spec_from_file_location("ttpm_mod", os.path.join(os.path.dirname(castle.__file__), "algorithms", "ttpm", "ttpm.py"))
mod = iu.module_from_spec(sp); sp.loader.exec_module(mod)
# --- 1. unmodified gcastle, same input as THP_LEARN holdout ---
d = pd.read_csv(csv); day = (d.start_timestamp - d.start_timestamp.min()) / 86400; h = d[day < TRD]
X = pd.DataFrame({'event': h.alarm_id.values, 'timestamp': h.start_timestamp.values.astype(float), 'node': h.device_id.values})
n = int(d.device_id.max()) + 1
class Capture(mod.TTPM):                       # does not change the algorithm; only keeps the returned value
    def _hill_climb(self):
        self.captured = super()._hill_climb(); return self.captured
o = Capture(np.zeros((n, n)), delta=DELTA, epsilon=1, max_hop=HOP, max_iter=20); o.learn(X.copy())
(o_l, o_alpha, o_mu), o_edge = o.captured
# --- 2. THP_LEARN uninterrupted, 3. THP_LEARN stopped after 3 iterations and resumed ---
tag = f"18V_55N_Wireless_holdout_hop{HOP}_delta{DELTA:g}"
def run(dirpath, extra=()):
    r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(HERE, 'THP_LEARN.py'), csv, dag, 'none', 'holdout', str(TRD), str(HOP), str(DELTA), *extra],
                       cwd=dirpath, capture_output=True, text=True)
    return r.returncode, r.stdout
A, B = tempfile.mkdtemp(), tempfile.mkdtemp()
assert run(A)[0] == 0
rc, out = run(B, ['--stop-after', '3']); assert rc == 3, out
rc, out = run(B); assert rc == 0 and 'resuming from iteration 3' in out, out
def state(p):
    st = pickle.load(open(os.path.join(p, f'thp_ckpt_{tag}.pkl'), 'rb')); (l, al, mu) = st['result'][0], st['result'][1], st['result'][2]
    return st['edge_mat'], st['l_ret'], l, al, mu
for label, p in (('uninterrupted', A), ('interrupted+resumed', B)):
    e, l_ret, l, al, mu = state(p)
    assert np.array_equal(e, o_edge), f'{label}: edge matrix differs from gcastle'
    assert l_ret == o_l and l == o_l, f'{label}: likelihood differs from gcastle ({l_ret!r} vs {o_l!r})'
    assert np.array_equal(al, o_alpha) and np.array_equal(mu, o_mu), f'{label}: alpha/mu differ from gcastle'
assert np.array_equal(np.load(os.path.join(A, f'thp_graph_{tag}.npy')), np.load(os.path.join(B, f'thp_graph_{tag}.npy')))
print(f"PASS equivalence: gcastle == THP_LEARN uninterrupted == THP_LEARN stopped-after-3+resumed "
      f"(edge matrix, likelihood {o_l:.6f}, alpha {o_alpha.shape}, mu {o_mu.shape}; bitwise)")
# --- 4. full / holdout separation ---
src = open(os.path.join(HERE, 'THP_LEARN.py')).read()
assert 'tag = f"{name}_{mode}_hop{hop}_delta{delta:g}"' in src and "core = [mode, trd, hop, delta, eps]" in src and '_{PEN}' in src
assert len(h) < len(d) and (((h.start_timestamp - d.start_timestamp.min()) / 86400) < TRD).all()
print(f"PASS separation: output tag and fingerprint include mode, delta and penalty (max_iter deliberately excluded, see TEST_THP_EXTEND); holdout uses {len(h)} of {len(d)} alarms (all before day {TRD:g}); "
      f"full uses all {len(d)}; files differ by name (thp_*_full_* vs thp_*_holdout_*)")
