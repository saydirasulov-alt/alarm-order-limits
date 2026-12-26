"""OTH: offset-aware topological Hawkes (G5, pre-registered in A2_PROTOCOL.md).
lambda_iu(t) = mu_i + sum_j alpha_ij sum_{m: type j, device in N(u), t_m < t} beta exp(-beta (t - t_m));  t_obs = t + o_type.
Joint penalised likelihood over mu, alpha >= 0 and offsets o, smoothed order indicator (Trouleau et al. 2019).
v1 (audit of package 13): the constraint is |o_raw| <= OMAX on the raw parameters, so pairwise offset differences are <= 2*OMAX.
The likelihood depends only on offset differences (a common shift is a gauge), so offsets are centred only for reporting.
v0 centred inside unpack(); that changes nothing in the likelihood but made the stated |o| <= OMAX bound misleading.
Options: exact_comp=True uses the exact exponential-kernel compensator with the end-of-window term (1 - exp(-beta (T - t_m))),
evaluated at the offset-corrected source time; win sets the pair window (default 600 s).
alpha[i, j] = effect of type j on type i; edge c -> e is scored by alpha[e, c].
v2 (audit of draft v3): comp='consistent' integrates exactly the kernel used in the intensity, i.e. the smoothed kernel
kappa(x) = beta exp(-beta max(x, 0)) sigmoid(x / GAMMA) restricted to the same observed-time pair window |t_n - t_m| <= win and to [0, T],
for each source event and target type, at the offset-corrected lag. The antiderivative of kappa is tabulated on a 0.02 s grid
(differentiable through linear interpolation). exact_comp=True (v1) integrates the unsmoothed, untruncated kernel; the default (v0) uses its total mass."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
BETA, GAMMA, OMAX, WIN = 1 / 60, 1.0, 60.0, 600.0

def kernel_antiderivative(beta, win, step=0.02, gamma=GAMMA):
    """grid x and G(x) = int_{-inf}^x kappa; covers lags up to win + 2*OMAX + 10 gamma in both directions."""
    L = win + 2 * OMAX + 10 * gamma; x = np.arange(-L, L + step, step)
    k = beta * np.exp(-beta * np.maximum(x, 0)) / (1 + np.exp(-np.clip(x / gamma, -50, 50)))
    G = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * step)])
    return x, G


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

def fit(t, a, u, N, n_dev, K, T, offsets=True, steps=3000, lr=0.05, l1=1e-3, seed=0, exact_comp=False, win=WIN, beta=BETA, return_mu=False, comp='default', gamma=GAMMA, init_al=0.01, init_o=0.0):
    t, a, u, tn, tm = build_pairs(np.asarray(t, float), np.asarray(a), np.asarray(u), N, win)
    nev = len(t); dt = jnp.array(t[tn] - t[tm]); an, am = jnp.array(a[tn]), jnp.array(a[tm]); aj = jnp.array(a)
    nsize = np.array([len(N[v]) for v in range(n_dev)]); src_w = jnp.array(nsize[u].astype(float))   # devices excited per source event
    tn_j = jnp.array(tn); tj = jnp.array(t); comp_mode = comp
    gx, gG = (jnp.array(v) for v in kernel_antiderivative(beta, win, gamma=gamma)); lo_m = jnp.array(np.maximum(-t, -win)); hi_m = jnp.array(np.minimum(T - t, win))
    def unpack(p):
        mu = jax.nn.softplus(p['mu']) * 1e-3; al = jax.nn.softplus(p['al'])
        o = OMAX * jnp.tanh(p['o']) if offsets else jnp.zeros(K)
        return mu, al, o
    def nll(p):
        mu, al, o = unpack(p)
        d = dt - (o[an] - o[am])                                    # physical lag after removing reporting offsets
        k = beta * jnp.exp(-beta * jax.nn.relu(d)) * jax.nn.sigmoid(d / gamma)
        lam = mu[aj] + jax.ops.segment_sum(al[an, am] * k, tn_j, num_segments=nev)
        if comp_mode == 'consistent':
            Dl = o[None, :] - o[aj][:, None]                                    # (event m, target type i): o_i - o_{a_m}
            I = jnp.interp(hi_m[:, None] - Dl, gx, gG) - jnp.interp(lo_m[:, None] - Dl, gx, gG)
            C = T * n_dev * mu.sum() + jnp.sum(src_w[:, None] * al[:, aj].T * I)
        elif exact_comp:
            rem = jnp.clip(T - (tj - o[aj]), 0.0, None)                       # remaining window after the (corrected) source time
            C = T * n_dev * mu.sum() + jnp.sum(src_w[:, None] * al[:, aj].T * (1 - jnp.exp(-beta * rem))[:, None])
        else:
            C = T * n_dev * mu.sum() + jnp.sum(src_w[:, None] * al[:, aj].T)
        return (-(jnp.sum(jnp.log(lam + 1e-12)) - C) + l1 * nev * al.sum()) / nev
    rng = np.random.default_rng(seed)
    p = {'mu': jnp.zeros(K), 'al': jnp.full((K, K), -3.0) + init_al * rng.standard_normal((K, K)), 'o': jnp.array(init_o * rng.standard_normal(K)) if init_o > 0 else jnp.zeros(K)}
    g = jax.jit(jax.value_and_grad(nll)); m = jax.tree.map(jnp.zeros_like, p); v = jax.tree.map(jnp.zeros_like, p)
    for s in range(1, steps + 1):
        f, gr = g(p)
        m = jax.tree.map(lambda m_, g_: 0.9 * m_ + 0.1 * g_, m, gr); v = jax.tree.map(lambda v_, g_: 0.999 * v_ + 0.001 * g_ ** 2, v, gr)
        p = jax.tree.map(lambda p_, m_, v_: p_ - lr * (m_ / (1 - 0.9 ** s)) / (jnp.sqrt(v_ / (1 - 0.999 ** s)) + 1e-12), p, m, v)
    mu, al, o = unpack(p); o = o - o.mean()                          # centred for reporting only (gauge)
    if return_mu: return np.array(al), np.array(o), float(f), len(tn), np.array(mu)
    return np.array(al), np.array(o), float(f), len(tn)

def heldout_nll(al, o, mu, t, a, u, N, n_dev, K, T, beta=BETA, win=WIN, comp='exact', gamma=GAMMA):
    """per-event negative log-likelihood (no penalty) of fixed parameters on new data, exact compensator."""
    t, a, u, tn, tm = build_pairs(np.asarray(t, float), np.asarray(a), np.asarray(u), N, win)
    d = (t[tn] - t[tm]) - (o[a[tn]] - o[a[tm]])
    k = beta * np.exp(-beta * np.maximum(d, 0)) / (1 + np.exp(-np.clip(d / gamma, -50, 50)))
    lam = mu[a] + np.bincount(tn, weights=al[a[tn], a[tm]] * k, minlength=len(t))
    nsize = np.array([len(N[v]) for v in range(n_dev)])
    if comp == 'consistent':
        gx, gG = kernel_antiderivative(beta, win, gamma=gamma); Dl = o[None, :] - o[a][:, None]
        I = np.interp(np.minimum(T - t, win)[:, None] - Dl, gx, gG) - np.interp(np.maximum(-t, -win)[:, None] - Dl, gx, gG)
        cterm = np.sum(nsize[u][:, None] * al[:, a].T * I)
    else:
        rem = np.clip(T - (t - o[a]), 0, None); cterm = np.sum(nsize[u][:, None] * al[:, a].T * (1 - np.exp(-beta * rem))[:, None])
    comp = T * n_dev * mu.sum() + cterm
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
