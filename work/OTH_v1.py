"""OTH: offset-aware topological Hawkes (G5, pre-registered in A2_PROTOCOL.md).
lambda_iu(t) = mu_i + sum_j alpha_ij sum_{m: type j, device in N(u), t_m < t} beta exp(-beta (t - t_m));  t_obs = t + o_type.
Joint penalised likelihood over mu, alpha >= 0 and offsets o, smoothed order indicator (Trouleau et al. 2019).
v1 (audit of package 13): the constraint is |o_raw| <= OMAX on the raw parameters, so pairwise offset differences are <= 2*OMAX.
The likelihood depends only on offset differences (a common shift is a gauge), so offsets are centred only for reporting.
v0 centred inside unpack(); that changes nothing in the likelihood but made the stated |o| <= OMAX bound misleading.
Options: exact_comp=True uses the exact exponential-kernel compensator with the end-of-window term (1 - exp(-beta (T - t_m))),
evaluated at the offset-corrected source time; win sets the pair window (default 600 s).
alpha[i, j] = effect of type j on type i; edge c -> e is scored by alpha[e, c]."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
BETA, GAMMA, OMAX, WIN = 1 / 60, 1.0, 60.0, 600.0

def neighbourhoods(A, hop1=True):
    n = len(A); return [np.r_[u, np.where(A[u])[0]] if hop1 else np.array([u]) for u in range(n)]

def build_pairs(t, a, u, N, win=WIN):
    """pairs (target n, source m), source on a device in N(target device), |t_n - t_m| <= WIN, n != m."""
    order = np.argsort(t); t, a, u = t[order], a[order], u[order]
    bydev = {}
    for idx, dv in enumerate(u): bydev.setdefault(dv, []).append(idx)
    bydev = {k: np.array(v) for k, v in bydev.items()}
    tn, tm = [], []
    for dv in np.unique(u):
        tgt = bydev[dv]; src = np.concatenate([bydev[v] for v in N[dv] if v in bydev])
        src = src[np.argsort(t[src])]; ts = t[src]
        lo = np.searchsorted(ts, t[tgt] - win, 'left'); hi = np.searchsorted(ts, t[tgt] + win, 'right')
        for k, n in enumerate(tgt):
            m = src[lo[k]:hi[k]]; m = m[m != n]
            tn.append(np.full(len(m), n)); tm.append(m)
    tn, tm = np.concatenate(tn), np.concatenate(tm)
    return t, a, u, tn, tm

def fit(t, a, u, N, n_dev, K, T, offsets=True, steps=3000, lr=0.05, l1=1e-3, seed=0, exact_comp=False, win=WIN, beta=BETA, return_mu=False):
    t, a, u, tn, tm = build_pairs(np.asarray(t, float), np.asarray(a), np.asarray(u), N, win)
    nev = len(t); dt = jnp.array(t[tn] - t[tm]); an, am = jnp.array(a[tn]), jnp.array(a[tm]); aj = jnp.array(a)
    nsize = np.array([len(N[v]) for v in range(n_dev)]); src_w = jnp.array(nsize[u].astype(float))   # devices excited per source event
    tn_j = jnp.array(tn); tj = jnp.array(t)
    def unpack(p):
        mu = jax.nn.softplus(p['mu']) * 1e-3; al = jax.nn.softplus(p['al'])
        o = OMAX * jnp.tanh(p['o']) if offsets else jnp.zeros(K)
        return mu, al, o
    def nll(p):
        mu, al, o = unpack(p)
        d = dt - (o[an] - o[am])                                    # physical lag after removing reporting offsets
        k = beta * jnp.exp(-beta * jax.nn.relu(d)) * jax.nn.sigmoid(d / GAMMA)
        lam = mu[aj] + jax.ops.segment_sum(al[an, am] * k, tn_j, num_segments=nev)
        if exact_comp:
            rem = jnp.clip(T - (tj - o[aj]), 0.0, None)                       # remaining window after the (corrected) source time
            comp = T * n_dev * mu.sum() + jnp.sum(src_w[:, None] * al[:, aj].T * (1 - jnp.exp(-beta * rem))[:, None])
        else:
            comp = T * n_dev * mu.sum() + jnp.sum(src_w[:, None] * al[:, aj].T)
        return (-(jnp.sum(jnp.log(lam + 1e-12)) - comp) + l1 * nev * al.sum()) / nev
    rng = np.random.default_rng(seed)
    p = {'mu': jnp.zeros(K), 'al': jnp.full((K, K), -3.0) + 0.01 * rng.standard_normal((K, K)), 'o': jnp.zeros(K)}
    g = jax.jit(jax.value_and_grad(nll)); m = jax.tree.map(jnp.zeros_like, p); v = jax.tree.map(jnp.zeros_like, p)
    for s in range(1, steps + 1):
        f, gr = g(p)
        m = jax.tree.map(lambda m_, g_: 0.9 * m_ + 0.1 * g_, m, gr); v = jax.tree.map(lambda v_, g_: 0.999 * v_ + 0.001 * g_ ** 2, v, gr)
        p = jax.tree.map(lambda p_, m_, v_: p_ - lr * (m_ / (1 - 0.9 ** s)) / (jnp.sqrt(v_ / (1 - 0.999 ** s)) + 1e-12), p, m, v)
    mu, al, o = unpack(p); o = o - o.mean()                          # centred for reporting only (gauge)
    if return_mu: return np.array(al), np.array(o), float(f), len(tn), np.array(mu)
    return np.array(al), np.array(o), float(f), len(tn)

def heldout_nll(al, o, mu, t, a, u, N, n_dev, K, T, beta=BETA, win=WIN):
    """per-event negative log-likelihood (no penalty) of fixed parameters on new data, exact compensator."""
    t, a, u, tn, tm = build_pairs(np.asarray(t, float), np.asarray(a), np.asarray(u), N, win)
    d = (t[tn] - t[tm]) - (o[a[tn]] - o[a[tm]])
    k = beta * np.exp(-beta * np.maximum(d, 0)) / (1 + np.exp(-np.clip(d / GAMMA, -50, 50)))
    lam = mu[a] + np.bincount(tn, weights=al[a[tn], a[tm]] * k, minlength=len(t))
    nsize = np.array([len(N[v]) for v in range(n_dev)]); rem = np.clip(T - (t - o[a]), 0, None)
    comp = T * n_dev * mu.sum() + np.sum(nsize[u][:, None] * al[:, a].T * (1 - np.exp(-beta * rem))[:, None])
    return float((-(np.sum(np.log(lam + 1e-12)) - comp)) / len(t))

def simulate(A, mu, alpha, beta, T, offsets, rng):
    """branching topological Hawkes: each type-j event on v spawns Poisson(alpha[i, j]) type-i children on every device in N1(v)."""
    N = neighbourhoods(A, True); n, K = len(A), len(mu); out = []
    gen = [(t, j, v) for v in range(n) for j in range(K) for t in rng.uniform(0, T, rng.poisson(mu[j] * T))]
    while gen:
        new = []
        for t, j, v in gen:
            if t > T: continue
            out.append((t, j, v))
            for w in N[v]:
                for i in range(K):
                    for _ in range(rng.poisson(alpha[i, j])): new.append((t + rng.exponential(1 / beta), i, w))
        gen = new
    E = np.array(out); t = E[:, 0] + offsets[E[:, 1].astype(int)]
    return t, E[:, 1].astype(int), E[:, 2].astype(int)
