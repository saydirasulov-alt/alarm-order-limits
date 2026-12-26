"""G2 implementation gate: NPHC on simulated exp-kernel Hawkes with known G, without and with constant per-dimension shifts
large enough to reverse the observed cause/effect order. Pass = top-k off-diagonal = true edges and correct direction, both cases."""
import numpy as np, sys
from NPHC import cumulants, fit, simulate_exp_hawkes
rng = np.random.default_rng(1)
K = 4; G = np.zeros((K, K)); G[1, 0] = 0.5; G[2, 1] = 0.4; G[3, 0] = 0.3          # edges 0->1, 1->2, 0->3
mu = np.array([0.05, 0.02, 0.02, 0.02]); beta = 1.0; T = 2e5; H = 20.0
seqs = simulate_exp_hawkes(mu, G, beta, T, rng)
true = {(0, 1), (1, 2), (0, 3)}
def order_share(a, b, s):                                   # P(first b event after an a event comes within 5 s | ...) proxy: cause-first share
    A, B = s[a], s[b]; idx = np.searchsorted(B, A); nxt = B[np.minimum(idx, len(B) - 1)] - A; prv = A - B[np.maximum(idx - 1, 0)]
    m = (np.abs(nxt) < 5) | (np.abs(prv) < 5); return float(np.mean((nxt < prv)[m]))
ok = True
for label, shift in (('no shift', np.zeros(K)), ('shifted (effects reported early)', np.array([6.0, 0.0, 0.0, 0.0]))):
    s = [np.sort(np.clip(x + shift[i], 0, T)) for i, x in enumerate(seqs)]
    Lam, C, Kc = cumulants(s, T, H); Gh, f = fit(Lam, C, Kc)
    off = [(Gh[i, j], j, i) for i in range(K) for j in range(K) if i != j]
    top = {(j, i) for _, j, i in sorted(off, reverse=True)[:3]}
    dirn = all(Gh[e, c] > Gh[c, e] for c, e in true)
    print(f"{label}: cause-first share 0->1 = {order_share(0, 1, s):.2f}; top-3 = {sorted(top)}; direction correct = {dirn}; loss {f:.2e}")
    print(np.round(Gh, 2))
    ok &= (top == true) and dirn
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
