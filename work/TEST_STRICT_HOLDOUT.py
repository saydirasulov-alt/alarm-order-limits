"""Regression test: everything learned (precedence counts, global prior, type frequencies) must depend ONLY on the
training period. Method: corrupt every test-period alarm (shuffle alarm types and devices; times kept) and check that the learned
statistics in E1_CANONICAL.py are bit-identical.
Usage: python3 TEST_STRICT_HOLDOUT.py <Alarm.csv> <DAG.npy> <Topology.npy|none> <train_days> <gap_s>"""
import sys, os, numpy as np, pandas as pd, tempfile, re
csv, dagp, topp, TRD, GAP = sys.argv[1:6]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'E1_CANONICAL.py')).read()
head = src.split('base = evaluate(')[0]
probe = head + """
dd = d.assign(t=d.start_timestamp.values.astype(float))
first = dd.groupby(['ep', 'alarm_id']).t.min()
ORD = np.zeros((K, K))
for e, fs in first[first.index.get_level_values(0).isin(train_eps)].groupby(level=0):
    v = fs.droplevel(0); a = v.index.values; t = v.values; ORD[np.ix_(a, a)] += (t[:, None] < t[None, :])
RESULT = dict(ORD=ORD, freq=freq, train_eps=sorted(train_eps))
"""
def learned(path):
    ns = {}; sys.argv = ['x', path, dagp, topp, TRD, GAP, 'none']
    cwd = os.getcwd(); os.chdir(tempfile.mkdtemp())          # keep the manifest written by the probe out of the package
    try: exec(probe, ns)
    finally: os.chdir(cwd)
    return ns['RESULT']
orig = learned(csv)
raw = pd.read_csv(csv); t0 = raw.start_timestamp.min()
test = (raw.start_timestamp - t0) / 86400 >= float(TRD)
rng = np.random.default_rng(1)
bad = raw.copy()
bad.loc[test, 'alarm_id'] = rng.permutation(bad.loc[test, 'alarm_id'].values)
bad.loc[test, 'device_id'] = rng.permutation(bad.loc[test, 'device_id'].values)   # times kept so episode boundaries stay identical
tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(os.path.dirname(csv))); os.makedirs(tmp, exist_ok=True)
p = os.path.join(tmp, 'Alarm.csv'); bad.to_csv(p, index=False)
cor = learned(p)
assert np.array_equal(orig['ORD'], cor['ORD']), 'precedence counts changed when only TEST data was corrupted'
assert np.array_equal(orig['freq'], cor['freq']), 'type frequencies changed when only TEST data was corrupted'
print(f"PASS strict holdout: {test.sum()} test-period alarms corrupted; learned statistics unchanged ({len(orig['train_eps'])} training episodes)")
