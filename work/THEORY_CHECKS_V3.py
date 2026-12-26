"""Population check of the dispersion-identifiability theorem: random non-negative DAGs G, Lambda = R mu, C = R diag(Lambda) R^T;
the recursion (sources = {i: C_ii = Lambda_i}, Schur complement, repeat) must return G exactly, and (Lambda, C) must not depend on offsets (they do not enter)."""
import numpy as np
rng = np.random.default_rng(0); worst = 0.0; ok = True
def identify(Lam, C, tol=1e-9):
    K = len(Lam); rem = list(range(K)); layers = []; Cc = C.copy()
    while rem:
        src = [i for a, i in enumerate(rem) if abs(Cc[a, a] - Lam[i]) < tol * max(1, Lam[i])]
        assert src, 'no source found'
        layers.append(src); keep = [a for a, i in enumerate(rem) if i not in src]; s = [a for a, i in enumerate(rem) if i in src]
        if keep: Cc = Cc[np.ix_(keep, keep)] - Cc[np.ix_(keep, s)] @ np.linalg.solve(Cc[np.ix_(s, s)], Cc[np.ix_(s, keep)])
        rem = [rem[a] for a in keep]
    order = [i for l in layers for i in l]; G = np.zeros((K, K)); L = np.linalg.cholesky(C[np.ix_(order, order)])   # C = (R L^1/2)(R L^1/2)^T, unit-lower R in this order
    Rp = L / np.sqrt(Lam[order])[None, :]; Gp = np.eye(K) - np.linalg.inv(Rp); G[np.ix_(order, order)] = Gp; return G, layers
for trial in range(2000):
    K = int(rng.integers(3, 12)); perm = rng.permutation(K); G = np.zeros((K, K))
    for a in range(K):
        for b in range(a):
            if rng.random() < 0.35: G[perm[a], perm[b]] = rng.uniform(0.05, 0.9)          # G[i, j] = effect of j on i
    mu = rng.uniform(0.1, 2.0, K); R = np.linalg.inv(np.eye(K) - G); Lam = R @ mu; C = R @ np.diag(Lam) @ R.T
    Gh, layers = identify(Lam, C); err = np.abs(Gh - G).max(); worst = max(worst, err); ok &= err < 1e-7
    par = (G > 0).any(1); ok &= all((abs(C[i, i] - Lam[i]) < 1e-9 * max(1, Lam[i])) == (not par[i]) for i in range(K))
msg = f"Dispersion identifiability, 2000 random DAGs (K = 3..11): G recovered exactly: {ok}; max abs error {worst:.2e}; C_ii = Lambda_i iff i has no parents: checked in every trial."
open('THEORY_CHECKS_V3.md', 'w').write("# Population check of the dispersion-identifiability theorem\n\n" + msg + "\n"); print(msg)
