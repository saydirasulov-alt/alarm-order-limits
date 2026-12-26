"""Runner for G13 (all estimators on simulated logs) and G14 (OTH gamma sensitivity). Run from the run directory with the environment active.
  python run_g13.py            start in the background (safe to re-run: finished work is skipped)
  python run_g13.py --status   progress
  python run_g13.py --collect  A2_g13_results.zip
MAXPAR13 = number of THP runs in parallel (default 4)."""
import os, sys, glob, json, time, zipfile, subprocess, threading
R = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(R, 'work'); G = os.path.join(C, 'G13'); SIM = os.path.join(R, 'data', 'sim'); LOGS = os.path.join(R, 'logs13')
PY = sys.executable; os.makedirs(LOGS, exist_ok=True)
ENV = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONWARNINGS='ignore', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2')
def run(args, cwd, log, env=ENV):
    with open(os.path.join(LOGS, log), 'a') as f:
        f.write(f'\n=== start {time.ctime()} {args}\n'); f.flush(); return subprocess.call([PY, '-W', 'ignore'] + args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
def datasets(): return sorted(glob.glob(os.path.join(SIM, 'SIM_*', 'SIM_*')))
def thp_done(tag): return any('"converged": true' in open(f).read() for f in glob.glob(os.path.join(G, f'thp_log_{tag}_full*.json')))
def fit_done(Q): return all(os.path.exists(os.path.join(Q, f'score_{m}.npy')) for m in ('OTH', 'NPHC', 'SHP'))
def job_thp():
    maxpar = int(os.environ.get('MAXPAR13', 4)); th = []
    for Q in datasets():
        tag = os.path.basename(Q)
        if thp_done(tag): continue
        while sum(t.is_alive() for t in th) >= maxpar: time.sleep(30)
        t = threading.Thread(target=run, args=([os.path.join(C, 'THP_LEARN.py'), os.path.join(Q, 'Alarm.csv'), os.path.join(Q, 'DAG.npy'), os.path.join(Q, 'Topology.npy'), 'full', '0', '1', '0.1', '1', '300', 'BIC'], G, f'THP_{tag}.log'))
        t.start(); th.append(t)
    for t in th: t.join()
def job_fit():
    for Q in datasets():
        if not fit_done(Q): run([os.path.join(G, 'G13_FIT.py'), Q, os.path.join(R, 'ext', 'SHP')], G, 'FIT.log')
def job_g14(): run([os.path.join(G, 'G14_GAMMA.py'), os.path.join(R, 'data', 'huawei')], G, 'G14.log')
def worker():
    if len(datasets()) < 8: run([os.path.join(G, 'G13_SIM.py'), os.path.join(R, 'data', 'huawei'), SIM], G, 'SIM.log')
    ts = [threading.Thread(target=f) for f in (job_thp, job_fit, job_g14)]
    for t in ts: t.start()
    for t in ts: t.join()
    run([os.path.join(G, 'G13_SCORE.py'), SIM, G], G, 'SCORE.log'); open(os.path.join(LOGS, 'ALL_DONE.txt'), 'w').write(time.ctime())
def status():
    ds = datasets(); print('simulated datasets:', len(ds), '/8')
    print('fits (OTH, NPHC, SHP) done:', sum(fit_done(Q) for Q in ds), '/8')
    for Q in ds:
        tag = os.path.basename(Q); lg = os.path.join(LOGS, f'THP_{tag}.log')
        if thp_done(tag): print(f'THP {tag}: finished')
        elif os.path.exists(lg):
            it = [l for l in open(lg, errors='ignore') if '[iter' in l]; print(f'THP {tag}: {it[-1].split("INFO:")[-1].strip()[:30] if it else "started"}')
    p = os.path.join(G, 'G14_results.jsonl'); print('G14 fits done:', sum(1 for _ in open(p)) if os.path.exists(p) else 0, '/6')
    print('All done' if os.path.exists(os.path.join(LOGS, 'ALL_DONE.txt')) else 'Still running (or stopped: run "python run_g13.py" again)')
def collect():
    out = os.path.join(R, 'A2_g13_results.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(LOGS, '*')) + glob.glob(os.path.join(G, '*.md')) + glob.glob(os.path.join(G, '*.csv')) + glob.glob(os.path.join(G, '*.jsonl')) + glob.glob(os.path.join(G, 'thp_log_*.json')) + [x for x in glob.glob(os.path.join(G, 'thp_graph_*.npy')) if '_iter' not in x] + glob.glob(os.path.join(SIM, '*', '*', 'score_*.npy')) + glob.glob(os.path.join(SIM, '*', '*', 'meta.json')):
            z.write(f, os.path.relpath(f, R))
    print('Created', out)
if __name__ == '__main__':
    a = sys.argv[1:]
    if '--worker' in a: worker()
    elif '--status' in a: status()
    elif '--collect' in a: collect()
    else:
        subprocess.Popen([PY, os.path.abspath(__file__), '--worker'], cwd=R, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        print('Started in the background. Check progress with:  python run_g13.py --status')
