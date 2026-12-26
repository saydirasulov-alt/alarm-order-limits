"""G30, THP part, fast exact search (compute amendment 2 of 2026-12-25 in A2_PROTOCOL.md).
Same search as gCastle 1.0.4 TTPM._hill_climb; the per-child likelihood term is computed by the unchanged EM loop for one child
and cached by (child, parent set). Usage: python3 G30_THP_FAST.py <k> <cond index 0..4> [--max_iter N]"""
import sys, os, json, time, re, logging, importlib.util as iu, numpy as np, pandas as pd, networkx as nx
from itertools import product
from G12_common import load
k, ci = int(sys.argv[1]), int(sys.argv[2]); CAP = int(sys.argv[sys.argv.index('--max_iter') + 1]) if '--max_iter' in sys.argv else 300
kind, B, seed = [('none', 0, 0), ('constructed', 30, 0), ('constructed', 120, 0), ('random', 30, 400), ('random', 30, 401)][ci]
out = f'G30thp_ds{k}_c{ci}.json'
if os.path.exists(out) and CAP == 300: sys.exit(0)
D, d, P = load(k); K = len(D)
tau = np.zeros(K, int)
for _ in range(K):
    for c, e in zip(*np.where(D)): tau[e] = max(tau[e], tau[c] + 1)
o = np.zeros(K) if kind == 'none' else (np.random.default_rng(seed).integers(-B, B + 1, K).astype(float) if kind == 'random' else np.round(B * (tau.max() - tau) / tau.max()).astype(float))
d = d.assign(t=d.t + o[d.alarm_id.values]); d = d.assign(t=d.t - d.t.min())
Adj = np.load(f'{P}/Topology.npy', allow_pickle=False) > 0
import castle
sp = iu.spec_from_file_location("ttpm_mod", os.path.join(os.path.dirname(castle.__file__), "algorithms", "ttpm", "ttpm.py")); mod = iu.module_from_spec(sp); sp.loader.exec_module(mod)

class FastTTPM(mod.TTPM):
    def _node_li(self, edge_mat, i):
        """The loop body of TTPM._em for child i, unchanged."""
        alpha = np.ones([self._max_hop + 1, len(self._event_names), len(self._event_names)]); alpha = alpha * edge_mat
        mu = np.ones(len(self._event_names))
        pa_i = set(np.where(edge_mat[:, i] == 1)[0]); li = -100000000000
        ind = np.where(self._event_indexes == i); x_i = self.tensor['times'].values[ind]
        while 1:
            lambda_i_sum = (self._decay_effects * alpha[:, :, i].T).sum() + mu[i] * self._T
            lambda_for_i = np.zeros(len(self.tensor)) + mu[i]
            for kk in range(self._max_hop + 1):
                lambda_for_i += np.matmul(self._effect_tensor_decays[kk, :], alpha[kk, :, i].T)
            lambda_for_i = lambda_for_i[ind]
            x_log_lambda = (x_i * np.log(lambda_for_i)).sum()
            new_li = -lambda_i_sum + x_log_lambda
            delta = new_li - li
            if delta < 0.1:
                return new_li
            li = new_li
            mu[i] = ((mu[i] / lambda_for_i) * x_i).sum() / self._T
            for j in pa_i:
                for kk in range(self._max_hop + 1):
                    upper = ((alpha[kk, j, i] * (self._effect_tensor_decays[kk, :, j])[ind] / lambda_for_i) * x_i).sum()
                    lower = self._decay_effects[j, kk]
                    if lower == 0:
                        alpha[kk, j, i] = 0
                        continue
                    alpha[kk, j, i] = upper / lower

    def _score(self, edge_mat):
        N = self._N
        if not nx.is_directed_acyclic_graph(nx.DiGraph((edge_mat - np.eye(N, N)))): return -100000000000000
        l_init = 0
        for i in range(N):
            key = (i, edge_mat[:, i].tobytes())
            if key not in self._cache: self._cache[key] = self._node_li(edge_mat, i); self.n_fits += 1
            l_init += self._cache[key]
        assert self._penalty == 'BIC'
        return l_init - (N + self._epsilon * edge_mat.sum() * (self._max_hop + 1)) * np.log(self.tensor['times'].sum()) / 2

    def _hill_climb(self):
        self._get_effect_tensor_decays(); self._cache = {}; self.n_fits = 0; self.trace = []
        edge_mat = np.eye(self._N, self._N); edge_mat[self.priori_knowledge.matrix == 1] = 1
        l_ret = self._score(edge_mat)
        for num_iter in range(self._max_iter):
            self.trace.append(float(l_ret)); print(f'[iter {num_iter}]: likelihood_score = {l_ret}', flush=True)
            stop_tag = True; base = edge_mat
            for e in product(range(self._N), range(self._N)):
                new_edge_mat = self._one_step_change(base, e, self.priori_knowledge)
                if new_edge_mat is base: continue          # the original refits the same graph here; its score equals the start score
                new_l = self._score(new_edge_mat)
                if new_l > l_ret: l_ret = new_l; stop_tag = False; edge_mat = new_edge_mat
            if stop_tag: self.converged = True; return (l_ret, None, None), edge_mat
        self.converged = False; return (l_ret, None, None), edge_mat

t1 = time.time(); X = pd.DataFrame({'event': d.alarm_id.values, 'timestamp': d.t.values.astype(float), 'node': d.device_id.values})
m = FastTTPM(Adj.astype(float), delta=0.1, epsilon=1, max_hop=1, penalty='BIC', max_iter=CAP); m.learn(X); G = np.asarray(m.causal_matrix).astype(bool); np.fill_diagonal(G, False)
tp = int((G & D).sum()); r = dict(dataset=k, kind=kind, B=B, seed=seed, events=len(d), THP_edges=int(G.sum()), THP_F1=2 * tp / (int(G.sum()) + int(D.sum())), THP_secs=round(time.time() - t1), iterations=len(m.trace), converged=bool(m.converged), node_fits=m.n_fits)
# comparison with the log of the original implementation, where one exists
lg = f'g30_ds{k}_c{ci}.log'; ref = [float(x) for x in re.findall(r'\[iter \d+\]: likelihood_score = (-?[0-9.e+]+)', open(lg).read())] if os.path.exists(lg) else []
n = min(len(ref), len(m.trace)); r.update(ref_iters=len(ref), compared=n, trace_identical=bool(n > 0 and all(repr(a) == repr(b) for a, b in zip(ref[:n], m.trace[:n]))), trace_max_abs_diff=(max(abs(a - b) for a, b in zip(ref[:n], m.trace[:n])) if n else None))
if CAP == 300: r['trace'] = m.trace; r['graph'] = G.astype(int).tolist(); open(out, 'w').write(json.dumps(r))
print(json.dumps({a: b for a, b in r.items() if a not in ('trace', 'graph')}))
