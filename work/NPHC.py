"""NPHC: non-parametric Hawkes integrated-cumulant matching (Achab, Bacry, Gaiffas, Mastromatteo, Muzy, JMLR 2018).
Own implementation (tick does not run on Python 3.13). Convention: G[i, j] = integrated kernel of the effect of type j on type i,
so a directed edge j -> i is scored by G[i, j].
Estimators (one realization on [0, T], integration support H):
  Lambda_i = N_i / T
  C_ij     = (1/T) sum_{tau in Z_i} (dN_j(tau) - 2 H Lambda_j),           dN_j(tau) = N_j(tau + H) - N_j(tau - H)
  Kc_ij    = K_iij = (1/T) sum_{tau in Z_j} (dN_i(tau) - 2 H Lambda_i)^2
             - (Lambda_j / T) sum_{tau, tau' in Z_i} (2H - |tau - tau'|)^+ + 4 H^2 Lambda_i^2 Lambda_j
Model with R = (I - G)^-1, L = diag(Lambda):  C = R L R^T,  Kc = (R*R) C^T + 2 [R * (C - R L)] R^T  (empirical C inside Kc, as in tick)
Loss = (1 - k) ||Kc(R) - Kc_hat||^2 + k ||C(R) - C_hat||^2, k = ||Kc_hat||^2 / (||Kc_hat||^2 + ||C_hat||^2); Adam from R0 = C_hat^{1/2} L^{-1/2}.
Shifting every event of one dimension by a constant leaves these integrated cumulants unchanged up to window-edge effects
(Trouleau et al. ICML 2021), so NPHC does not use the observed cross-type order."""
import numpy as np, jax, jax.numpy as jnp
from scipy.linalg import sqrtm
jax.config.update('jax_enable_x64', True)

def _counts_around(t_sorted, centers, H):
    return np.searchsorted(t_sorted, centers + H, 'right') - np.searchsorted(t_sorted, centers - H, 'left')

def _pair_kernel_sum(t, H):
    """sum over ordered pairs (a, b), a == b included, of (2H - |t_a - t_b|)^+."""
    t = np.sort(t); P = np.concatenate([[0.0], np.cumsum(t)]); n = len(t); a = np.arange(n)
    hi = np.searchsorted(t, t + 2 * H, 'left'); lo = np.searchsorted(t, t - 2 * H, 'right')
    right = (P[hi] - P[a + 1]) - t * (hi - a - 1); left = t * (a - lo) - (P[a] - P[lo])
    cnt = hi - lo
    return float(np.sum(2 * H * cnt - right - left))

def cumulants(seqs, T, H):
    """seqs: list of K sorted timestamp arrays on [0, T]."""
    K = len(seqs); Lam = np.array([len(s) / T for s in seqs]); C = np.zeros((K, K)); Kc = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            C[i, j] = np.sum(_counts_around(seqs[j], seqs[i], H) - 2 * H * Lam[j]) / T
    S = np.array([_pair_kernel_sum(s, H) for s in seqs])
    for i in range(K):
        for j in range(K):
            d = _counts_around(seqs[i], seqs[j], H) - 2 * H * Lam[i]
            Kc[i, j] = np.sum(d ** 2) / T - Lam[j] / T * S[i] + 4 * H ** 2 * Lam[i] ** 2 * Lam[j]
    C = (C + C.T) / 2
    return Lam, C, Kc

def fit(Lam, C, Kc, iters=8000, lr=1e-2, seed=0):
    L = jnp.diag(Lam); kap = float(np.sum(Kc ** 2) / (np.sum(Kc ** 2) + np.sum(C ** 2)))
    sc_K, sc_C = np.sum(Kc ** 2), np.sum(C ** 2)
    Cj, Kj = jnp.array(C), jnp.array(Kc)
    def loss(R):
        Cm = R @ L @ R.T; Km = (R * R) @ Cj.T + 2 * (R * (Cj - R @ L)) @ R.T
        return (1 - kap) * jnp.sum((Km - Kj) ** 2) / sc_K + kap * jnp.sum((Cm - Cj) ** 2) / sc_C
    g = jax.jit(jax.value_and_grad(loss))
    R = jnp.array(np.real(sqrtm(C)) @ np.diag(1 / np.sqrt(np.maximum(Lam, 1e-12))))
    m = jnp.zeros_like(R); v = jnp.zeros_like(R); b1, b2 = 0.9, 0.999
    for t in range(1, iters + 1):
        f, gr = g(R); m = b1 * m + (1 - b1) * gr; v = b2 * v + (1 - b2) * gr ** 2
        R = R - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + 1e-12)
    R = np.array(R); G = np.eye(len(Lam)) - np.linalg.inv(R)
    return G, float(f)

def simulate_exp_hawkes(mu, G, beta, T, rng):
    """Branching simulation; G[i, j] = expected number of type-i children of a type-j event; Exp(beta) delays."""
    K = len(mu); ev = [[] for _ in range(K)]; gen = []
    for j in range(K):
        ts = rng.uniform(0, T, rng.poisson(mu[j] * T)); gen += [(t, j) for t in ts]
    while gen:
        new = []
        for t, j in gen:
            if t > T: continue
            ev[j].append(t)
            for i in range(K):
                for _ in range(rng.poisson(G[i, j])):
                    new.append((t + rng.exponential(1 / beta), i))
        gen = new
    return [np.sort(np.array(e)) for e in ev]
