"""Runner for G17: THP (converged) and SHP on the collapsed datasets (rho = 600 s). From the run directory:
  env/bin/python run_g17.py | --status | --collect"""
import os, sys, glob, json, time, zipfile, subprocess, threading
R = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(R, 'work'); G = os.path.join(C, 'G17'); COL = os.path.join(R, 'data', 'col'); LOGS = os.path.join(R, 'logs17')
PY = sys.executable; os.makedirs(LOGS, exist_ok=True)
ENV = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONWARNINGS='ignore')
def run(args, cwd, log):
    with open(os.path.join(LOGS, log), 'a') as f:
        f.write(f'\n=== start {time.ctime()} {args}\n'); f.flush(); return subprocess.call([PY, '-W', 'ignore'] + args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
def datasets(): return sorted(glob.glob(os.path.join(COL, 'COL_*_r600', 'COL_*_r600')))
def thp_done(tag): return any('"converged": true' in open(f).read() for f in glob.glob(os.path.join(G, f'thp_log_{tag}_full*.json')))
def thp_one(Q):
    tag = os.path.basename(Q); top = os.path.join(Q, 'Topology.npy'); topo, hop = (top, '1') if os.path.exists(top) else ('none', '0')
    run([os.path.join(C, 'THP_LEARN.py'), os.path.join(Q, 'Alarm.csv'), os.path.join(Q, 'DAG.npy'), topo, 'full', '0', hop, '0.1', '1', '300', 'BIC'], G, f'THP_{tag}.log')
def job_thp():
    th = []
    for Q in datasets():
        if not thp_done(os.path.basename(Q)): t = threading.Thread(target=thp_one, args=(Q,)); t.start(); th.append(t)
    for t in th: t.join()
def job_shp():
    for Q in datasets():
        if not os.path.exists(os.path.join(Q, 'score_SHP.npy')): run([os.path.join(G, 'G17_SHP.py'), Q, os.path.join(R, 'ext', 'SHP')], G, 'SHP.log')
def worker():
    if len(datasets()) < 5: run([os.path.join(G, 'G17_PREP.py'), os.path.join(R, 'data', 'huawei'), os.path.join(R, 'data', 'csl'), COL, '600'], G, 'PREP.log')
    ts = [threading.Thread(target=f) for f in (job_thp, job_shp)]
    for t in ts: t.start()
    for t in ts: t.join()
    open(os.path.join(LOGS, 'ALL_DONE.txt'), 'w').write(time.ctime())
def status():
    ds = datasets(); print('collapsed datasets:', len(ds), '/5'); print('SHP done:', sum(os.path.exists(os.path.join(Q, 'score_SHP.npy')) for Q in ds), '/5')
    for Q in ds:
        tag = os.path.basename(Q); lg = os.path.join(LOGS, f'THP_{tag}.log')
        if thp_done(tag): print(f'THP {tag}: finished')
        elif os.path.exists(lg):
            it = [l for l in open(lg, errors='ignore') if '[iter' in l]; print(f'THP {tag}: {it[-1].split("INFO:")[-1].strip()[:12] if it else "started"}')
    print('All done' if os.path.exists(os.path.join(LOGS, 'ALL_DONE.txt')) else 'Still running (or stopped: run again to resume)')
def collect():
    out = os.path.join(R, 'A2_g17_results.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(LOGS, '*')) + glob.glob(os.path.join(G, 'thp_log_*.json')) + [x for x in glob.glob(os.path.join(G, 'thp_graph_*.npy')) if '_iter' not in x] + glob.glob(os.path.join(COL, '*', '*', 'score_SHP.npy')) + glob.glob(os.path.join(COL, '*', '*', 'meta.json')):
            z.write(f, os.path.relpath(f, R))
    print('Created', out)
if __name__ == '__main__':
    a = sys.argv[1:]
    if '--worker' in a: worker()
    elif '--status' in a: status()
    elif '--collect' in a: collect()
    else:
        subprocess.Popen([PY, os.path.abspath(__file__), '--worker'], cwd=R, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True); print('Started in the background.')
