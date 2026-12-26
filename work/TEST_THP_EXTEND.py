"""Regression test for extending a run (G1c): a run capped at max_iter = 20 and then resumed with max_iter = N must be
bitwise identical to a run started from scratch with max_iter = N. It compares edge matrix, likelihood, alpha and mu.
It also checks that BIC and AIC write separate files, have separate fingerprints and get different penalised scores.
Uses 18V holdout (fast). Usage: python3 TEST_THP_EXTEND.py <18V Alarm.csv> <18V DAG.npy> [N=26]"""
import sys, os, subprocess, tempfile, pickle, numpy as np
csv, dag = map(os.path.abspath, sys.argv[1:3]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 26
HERE = os.path.dirname(os.path.abspath(__file__))
def run(d, it, pen='BIC'):
    r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(HERE, 'THP_LEARN.py'), csv, dag, 'none', 'holdout', '120', '0', '0.1', '1', str(it), pen],
                       cwd=d, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-2000:]; return r.stdout
def st(d, suffix=''):
    s = pickle.load(open(os.path.join(d, f'thp_ckpt_18V_55N_Wireless_holdout_hop0_delta0.1{suffix}.pkl'), 'rb'))
    return s['edge_mat'], s['l_ret'], s['result'][1], s['result'][2], s['next_iter'], s['done']
A, B = tempfile.mkdtemp(), tempfile.mkdtemp()
run(A, N)                                   # scratch, cap N
run(B, 20); e20 = st(B)                      # cap 20
out = run(B, N); assert 'resuming from iteration 20' in out or e20[5], out   # extend 20 -> N from the checkpoint
a, b = st(A), st(B)
assert np.array_equal(a[0], b[0]) and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3]) and a[4:] == b[4:], 'extended run differs'
print(f"PASS extend: scratch(max_iter={N}) == capped(20)+extended({N}); next_iter {a[4]}, done {a[5]}, likelihood {a[1]:.6f}; bitwise")
C = tempfile.mkdtemp(); run(C, 20, 'AIC'); c = st(C, '_AIC')
assert os.path.exists(os.path.join(C, 'thp_ckpt_18V_55N_Wireless_holdout_hop0_delta0.1_AIC.pkl')) and not os.path.exists(os.path.join(C, 'thp_ckpt_18V_55N_Wireless_holdout_hop0_delta0.1.pkl'))
assert c[1] != e20[1], 'AIC and BIC penalised scores are identical: penalty not applied'
print(f"PASS penalty: AIC writes *_AIC files only; penalised score AIC {c[1]:.3f} vs BIC {e20[1]:.3f} (difference {c[1]-e20[1]:+.3f}); "
      f"graphs at iteration 20 {'identical' if np.array_equal(c[0], e20[0]) else 'different'}")
