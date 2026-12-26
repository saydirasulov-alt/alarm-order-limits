"""Figure 1: architecture of the OCC audit (data flow). Inputs (left) pass through the numbered steps of three checks to the reports (right).
Each step shows a miniature of what it computes; the report panels plot the stored audit output for 24V_439N_Microwave (occ_examples/occ_24V_*; Table 1 of the paper)."""
import sys, numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from figstyle import *
plt.rcParams['figure.constrained_layout.use'] = False
XM, YM = 100.0, 105.0; H = W * YM / XM                      # square units, so circles are circles
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.axis('off'); ax.grid(False)
TINT = {BLUE: '#eaf1f8', VERM: '#fbf0e9', GREEN: '#e9f6f2'}; SOFT = {BLUE: '#b7d0e6', VERM: '#edc7b2', GREEN: '#a9d9cd'}; PAPER = '#f6f8fa'
FS_NAME, FS_Q, FS_T, FS_C, FS_S = 7.0, 6.0, 6.3, 5.5, 5.2   # lane name, question, card title, caption, small labels
def box(x, y, w, h, ec, fc, lw=0.7, z=3, r=0.9): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', lw=lw, edgecolor=ec, facecolor=fc, zorder=z))
def arrow(p, q, c=INK, lw=0.9, z=5, ms=7): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=z))
def line(xs, ys, c=INK, lw=0.9, z=4, **k): ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle='round', **k)
def badge(x, y, t, c, r=1.5, fs=6.0): ax.add_patch(Circle((x, y), r, color=c, lw=0, zorder=8)); ax.text(x, y - 0.06, t, color='white', fontsize=fs, fontweight='bold', ha='center', va='center', zorder=9)
def mark(x, y, ok, c, s=0.55, lw=1.0):
    if ok: line([x - s, x - s * 0.25, x + s], [y, y - s * 0.75, y + s * 0.8], c, lw, z=9)
    else: line([x - s, x + s], [y - s, y + s], c, lw, z=9); line([x - s, x + s], [y + s, y - s], c, lw, z=9)
def T(x, y, s, fs=FS_S, c=MUTED, **k): ax.text(x, y, s, fontsize=fs, color=c, zorder=8, **{'va': 'center', 'ha': 'left', **k})

# ---------- miniatures (drawn inside x0..x1, y0..y1) ----------
def g_episodes(x0, x1, y0, y1, c):
    yb = y0 + 0.40 * (y1 - y0); line([x0, x1], [yb, yb], GREY, 0.6)
    for a, b, n in ((0.03, 0.27, 5), (0.39, 0.58, 4), (0.72, 0.97, 5)):
        xa, xb = x0 + a * (x1 - x0), x0 + b * (x1 - x0); box(xa - 0.5, yb - 1.7, xb - xa + 1.0, 3.4, c, SOFT[c], lw=0.5, z=5, r=0.5)
        for t in np.linspace(xa, xb, n) + np.array([0, .25, -.2, .15, 0][:n]): line([t, t], [yb - 1.1, yb + 1.1], INK, 0.7, z=6)
    T((x0 + x1) / 2, y1 - 0.4, 'three episodes', ha='center')
def g_order(x0, x1, y0, y1, c):
    for k, (pp, cc) in enumerate(((0.10, 0.52), (0.22, 0.70), (0.62, 0.20))):
        yy = y1 - 0.7 - k * (y1 - y0 - 1.0) / 2.0; xr = x0 + 0.76 * (x1 - x0); line([x0, xr], [yy, yy], LIGHT, 0.7)
        ax.plot(x0 + pp * (xr - x0) + 0.6, yy, 'o', ms=3.8, color=c, mec='white', mew=0.4, zorder=6); ax.plot(x0 + cc * (xr - x0) + 0.6, yy, 's', ms=3.4, mfc='white', mec=VERM if k == 2 else c, mew=0.9, zorder=6)
        mark(x1 - 0.7, yy, k != 2, VERM if k == 2 else c)
def g_test(x0, x1, y0, y1, c):
    t = np.linspace(-3, 3, 80); xs = x0 + (t + 3) / 6 * (x1 - x0) * 0.76; ys = y0 + 0.3 + np.exp(-t ** 2 / 2) * (y1 - y0 - 1.3)
    ax.fill_between(xs, y0 + 0.3, ys, color=SOFT[c], lw=0, zorder=5); line(xs, ys, c, 0.8, z=6); line([x0, x1], [y0 + 0.3, y0 + 0.3], GREY, 0.6)
    xo = x0 + 0.90 * (x1 - x0); line([xo, xo], [y0 + 0.3, y1 - 2.8], INK, 0.9, z=6); ax.plot(xo, y1 - 2.8, 'o', ms=3.2, color=INK, zorder=7)
    T(x0 + 0.38 * (x1 - x0), y0 + 1.7, 'null', ha='center', c=INK); T(x1 + 0.2, y1 - 0.6, 'observed', ha='right', fs=5.0)
def g_log(x0, x1, y0, y1, c):
    t = np.linspace(0, 1, 60); f = 1 - np.exp(-4.5 * t); xs = x0 + t * (x1 - x0) * 0.9; ys = y0 + 0.6 + f * (y1 - y0 - 1.6)
    line([x0, x1], [y0 + 0.3, y0 + 0.3], GREY, 0.6); line([x0, x0], [y0 + 0.3, y1], GREY, 0.6); line(xs, ys, c, 1.0, z=6); ax.plot(xs[-1], ys[-1], 'o', ms=3.6, color=c, mec='white', mew=0.4, zorder=7)
    T(xs[-1] + 0.2, ys[-1] - 1.7, 'stop', ha='center'); T(x1, y0 + 1.4, 'iterations', ha='right'); T(x0 + 0.8, y1 - 0.5, 'score')
def g_ceiling(x0, x1, y0, y1, c):
    t = np.linspace(0, 1, 60); f = 2 * t / (t + 0.75) / (2 / 1.75); xs = x0 + t * (x1 - x0) * 0.95; ys = y0 + 0.5 + f * (y1 - y0 - 1.0)
    line([x0, x1], [y0 + 0.3, y0 + 0.3], GREY, 0.6); line([x0, x0], [y0 + 0.3, y1], GREY, 0.6); line(xs, ys, GREY, 0.9, z=5, ls=(0, (3, 1.6)))
    k = 14; line([xs[k], xs[k]], [y0 + 0.3, y1], c, 0.9, z=6); ax.plot(xs[k], ys[k], 'o', ms=3.8, color=c, mec='white', mew=0.4, zorder=7)
    T(xs[k] + 0.8, y0 + 1.4, 'cap $m$', c=INK); T(x1, ys[-1] - 1.9, 'largest F1', ha='right')
def g_venn(x0, x1, y0, y1, c, l1, l2, mid, dx=0.0):
    cy = (y0 + y1) / 2; r = min((y1 - y0) / 2, 2.8); cx = (x0 + x1) / 2 - 1.2 + dx; d = r * 0.62
    for xx in (cx - d, cx + d): ax.add_patch(Circle((xx, cy), r, fc=c, alpha=0.26, ec=c, lw=0.8, zorder=5))
    T(cx - d - r - 0.45, cy, l1, ha='right', c=INK, linespacing=1.05); T(cx + d + r + 0.45, cy, l2, ha='left', c=INK, linespacing=1.05); T(cx, cy, mid, fs=6.0, ha='center', c=INK)
def i_table(x, y, c=GREY):
    for k in range(3): line([x + 0.6, x + 1.3], [y - k * 1.0] * 2, c, 1.0, z=7); line([x + 1.8, x + 3.6], [y - k * 1.0] * 2, LIGHT, 1.0, z=7)
def i_net(x, y, c=GREY, arrows=False):
    P = [(x, y), (x + 2.0, y + 1.0), (x + 1.8, y - 1.3), (x + 3.9, y - 0.2)]
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):
        if arrows: ax.add_patch(FancyArrowPatch(P[a], P[b], arrowstyle='-|>', mutation_scale=4.2, lw=0.6, color=c, shrinkA=1.2, shrinkB=2.1, zorder=7))
        else: line([P[a][0], P[b][0]], [P[a][1], P[b][1]], c, 0.7, z=7)
    for px, py in P: ax.plot(px, py, 'o', ms=2.6, color=c, mec='white', mew=0.3, zorder=8)
def i_steps(x, y, c=GREY): line([x, x + 0.9, x + 0.9, x + 1.9, x + 1.9, x + 2.9, x + 2.9, x + 3.6], [y - 1.3, y - 1.3, y - 0.5, y - 0.5, y + 0.3, y + 0.3, y + 0.9, y + 0.9], c, 0.9, z=7)

def card(x, y, w, h, c, num, title, cap, glyph, *ga):
    box(x, y, w, h, c, 'white'); badge(x + 2.0, y + h - 2.0, str(num), c, r=1.2, fs=5.6)
    glyph(x + 4.4, x + w - 1.3, y + 5.3, y + h - 1.0, c, *ga)
    ax.text(x + 1.1, y + 3.55, title, fontsize=FS_T, fontweight='bold', va='center', zorder=8)
    if cap == 'legend':                                  # symbols of the order miniature
        ax.plot(x + 1.7, y + 1.45, 'o', ms=3.4, color=c, mec='white', mew=0.4, zorder=8); T(x + 2.6, y + 1.4, 'parent', fs=FS_C)
        ax.plot(x + 8.2, y + 1.45, 's', ms=3.0, mfc='white', mec=c, mew=0.9, zorder=8); T(x + 9.1, y + 1.4, 'child', fs=FS_C)
    else: T(x + 1.1, y + 1.4, cap, fs=FS_C)
IX, IW = 1.8, 13.6                                         # input column
def inbox(yc, h, title, icon, optional=False, **k):
    box(IX, yc - h / 2, IW, h, GREY, PAPER); icon(IX + 1.0, yc + (1.0 if icon is i_table else 0.2), MUTED, **k)
    if optional: T(IX + IW - 0.8, yc - h / 2 + 1.0, 'optional', fs=5.0, ha='right')
    ax.text(IX + 5.7, yc + (0.75 if optional else 0), title, fontsize=5.7, fontweight='bold', va='center', linespacing=1.05, zorder=8)

LH = 25.0; GAP = 2.4; LX = 17.1; LANE = 0.5; O24 = pd.read_csv('occ_examples/occ_24V_order.csv'); O24 = O24[O24.testable].sort_values('parent_first_share').reset_index(drop=True)
RX, RW = 68.6, 30.0; C24 = pd.read_csv('occ_examples/occ_24V_ceiling.csv')
Y0 = [1.0 + 2 * (LH + GAP), 1.0 + LH + GAP, 1.0]; top = Y0[0] + LH
ax.text(0.5, top + 2.0, '(b)', fontsize=7.0, fontweight='bold', ha='left', va='center')
for x, t in ((IX + 3.4, 'INPUTS'), (LX + 1.7, 'OCC AUDIT   three checks, no model is fitted'), (RX, 'REPORTS   stored output for 24V')):
    ax.text(x, top + 2.0, t.split('   ')[0], fontsize=6.0, fontweight='bold', color=MUTED, ha='left', va='center')
    if '   ' in t: T(x + (13.0 if x < 50 else 10.6), top + 2.0, t.split('   ')[1], fs=5.6)
line([0.5, 99.5], [top + 0.75, top + 0.75], LIGHT, 0.6, z=1)
lanes = [(BLUE, 'O', 'Order reliability', 'Is the expert parent logged before its child?'), (VERM, 'C', 'Convergence', 'Did the graph search stop at the iteration cap?'),
         (GREEN, 'C', 'Reference ceiling', 'How far can a score against the reference be from the truth?')]
taps = []
for li, (c, letter, name, question) in enumerate(lanes):
    y0 = Y0[li]; box(LANE, y0, 99.5 - LANE, LH - 0.6, TINT[c], TINT[c], lw=0, z=1, r=1.2); yt = y0 + LH - 3.4
    badge(IX + 1.65, yt, letter, c, r=1.65, fs=6.6); ax.text(IX + 4.3, yt, name, fontsize=FS_NAME, fontweight='bold', va='center', zorder=8); T(44.0, yt - 0.05, question, fs=FS_Q)
    by, bh = y0 + 6.2, 13.0; mid = by + bh / 2; x0, x1 = LX + 1.7, 66.0; g = 2.4; rx, rw = RX, RW
    if li == 0:
        w = (x1 - x0 - 2 * g) / 3; xs = [x0 + k * (w + g) for k in range(3)]
        card(xs[0], by, w, bh, c, 1, 'Build episodes', 'group by time gaps', g_episodes)
        card(xs[1], by, w, bh, c, 2, 'Compare order', 'legend', g_order)
        card(xs[2], by, w, bh, c, 3, 'Test the order', 'two tests, bootstrap', g_test)
        for yy, t1, ic, op in ((mid + 3.4, 'Alarm log', i_table, False), (mid - 3.4, 'Device\ntopology', i_net, True)): inbox(yy, 5.9, t1, ic, op); arrow((IX + IW + 0.2, yy), (xs[0] - 0.3, yy))
        tap = xs[1] + w / 2
    else:
        w = (x1 - x0 - g) / 2; xs = [x0, x0 + w + g]
        if li == 1:
            card(xs[0], by, w, bh, c, 1, 'Read the search log', 'iterations, cap, stopping reason', g_log)
            card(xs[1], by, w, bh, c, 2, 'Compute the cap ceiling', 'F1 ceiling of the cap (Prop. 3)', g_ceiling)
            inbox(mid, 5.9, 'Search log', i_steps); tap = xs[1] + w / 2
        else:
            card(xs[0], by, w, bh, c, 1, 'Score the estimate', 'F1 against the reference graph', g_venn, 'estimate', 'reference', '', -0.75)
            card(xs[1], by, w, bh, c, 2, 'Bound the true score', 'per assumed overlap $\\rho$ (Prop. 4)', g_venn, 'reference', 'true\ngraph', '$\\rho$', 0.6)
            inbox(mid, 5.9, 'Estimated\ngraph', i_net, arrows=True); tap = xs[0] + w / 2
        arrow((IX + IW + 0.2, mid), (xs[0] - 0.3, mid))
    for k in range(1, len(xs)): arrow((xs[k - 1] + w + 0.3, mid), (xs[k] - 0.3, mid), c)
    # shared input: the reference graph enters the step that uses it, from below
    cw, ch = 20.4, 3.2; cx0, cy0 = tap - cw / 2, y0 + 1.1; box(cx0, cy0, cw, ch, GREY, PAPER, r=0.8); i_net(cx0 + 1.3, cy0 + ch / 2 + 0.2, MUTED, arrows=True)
    ax.text(cx0 + 6.8, cy0 + ch / 2 - 0.05, 'Reference graph $R$', fontsize=5.7, fontweight='bold', va='center', zorder=8); arrow((tap, cy0 + ch + 0.1), (tap, by - 0.2))
    # ---------- report card: stored audit output for 24V, plotted ----------
    box(rx, by, rw, bh, c, 'white', lw=1.0); arrow((xs[-1] + w + 0.3, mid), (rx - 0.3, mid), c)
    title = ('Order table', 'Verdict', 'F1 interval')[li]; ax.text(rx + 1.1, by + bh - 2.0, title, fontsize=FS_T, fontweight='bold', va='center', zorder=8)
    px0, px1, py0, py1 = rx + 2.4, rx + 13.6, by + 2.9, by + bh - 4.6; kx = rx + 15.8          # plot area and key column
    line([px0, px1], [py0, py0], GREY, 0.6); X = lambda v, lo, hi: px0 + (v - lo) / (hi - lo) * (px1 - px0); Y = lambda v, lo, hi: py0 + (v - lo) / (hi - lo) * (py1 - py0)
    def key(k, col, a, b, ok=None):
        yy = by + bh - (2.9 if li == 0 else 4.4) - k * (3.3 if li == 0 else 4.0)
        if ok is None: ax.plot(kx + 0.6, yy + 0.75, 'o', ms=3.4, color=col, zorder=8)
        else: ax.add_patch(Circle((kx + 0.6, yy + 0.05), 0.95, color=col, lw=0, zorder=8)); mark(kx + 0.6, yy + 0.05, ok, 'white', s=0.42, lw=0.9)
        ax.text(kx + 2.2, yy + 0.8, a, fontsize=FS_C, fontweight='bold', color=INK, va='center', zorder=8); T(kx + 2.2, yy - 0.85, b, fs=FS_S - 0.2)
    if li == 0:                                             # every testable edge: parent-first share with bootstrap interval
        col = {'child first (reversed)': VERM, 'no reliable order': GREY, 'parent first': BLUE}; n = len(O24)
        line([X(0.5, 0, 1)] * 2, [py0, py1 + 0.3], INK, 0.5, z=4, ls=(0, (2.5, 1.6)))
        for k, r_ in O24.iterrows():
            yy = py0 + 0.35 + k / (n - 1) * (py1 - py0 - 0.35); line([X(r_.boot_lo, 0, 1), X(r_.boot_hi, 0, 1)], [yy, yy], col[r_.verdict], 0.35, z=5, alpha=0.55)
            ax.plot(X(r_.parent_first_share, 0, 1), yy, 'o', ms=1.25, color=col[r_.verdict], mew=0, zorder=6)
        for v, t in ((0, '0'), (0.5, 'parent-first share'), (1, '1')): T(X(v, 0, 1), py0 - 1.1, t, ha='center', fs=5.0)
        T(X(0.5, 0, 1), py1 + 1.0, '0.5', ha='center', fs=FS_S - 0.2)
        cnt = O24.verdict.value_counts()
        for k, (v, lab) in enumerate((('parent first', 'parent first'), ('no reliable order', 'no reliable order'), ('child first (reversed)', 'child first'))): key(k, col[v], str(cnt[v]), lab)
    if li == 1:                                             # ceiling of Proposition 3 for r = 137, default cap and converged run
        r_ = 137; m = np.arange(0, 101); line([px0, px0], [py0, py1 + 0.3], GREY, 0.6); line(X(m, 0, 100), Y(2 * m / (m + r_), 0, 0.9), GREY, 0.8, z=5, ls=(0, (3, 1.6)))
        line([X(20, 0, 100)] * 2, [py0, py1 + 0.3], VERM, 0.8, z=5); ax.plot(X(20, 0, 100), Y(40 / 157, 0, 0.9), 'o', ms=3.4, color=VERM, mec='white', mew=0.4, zorder=7)
        ax.plot(X(80, 0, 100), Y(0.3519, 0, 0.9), 'o', ms=3.4, color=BLUE, mec='white', mew=0.4, zorder=7)
        for v, t in ((0, '0'), (20, '20'), (80, '80')): T(X(v, 0, 100), py0 - 1.1, t, ha='center')
        T(px1, Y(0.55, 0, 0.9), 'ceiling', ha='right', fs=FS_S - 0.2)
        key(0, VERM, 'F1 at most 0.255', 'default cap of 20', False); key(1, BLUE, 'F1 0.352', 'converged at 80', True)
    if li == 2:                                             # interval of Proposition 4 from the stored ceiling table
        d = C24[C24.overlap_rho >= 0.5]; line([px0, px0], [py0, py1 + 0.3], GREY, 0.6); xx = X(d.overlap_rho, 0.5, 1); lo = Y(d.f1_vs_generating_min, 0, 1); hi = Y(d.f1_vs_generating_max, 0, 1)
        ax.fill_between(xx, lo, hi, color=SOFT[c], lw=0, zorder=5); line(xx, lo, c, 0.8, z=6); line(xx, hi, c, 0.8, z=6); yy = Y(0.3519, 0, 1); line([px0, px1], [yy, yy], INK, 0.6, z=7, ls=(0, (2.5, 1.6)))
        for v, t in ((0.5, '0.5'), (0.75, 'overlap $\\rho$'), (1, '1')): T(X(v, 0.5, 1), py0 - 1.1, t, ha='center')
        T(px0 - 0.4, Y(1, 0, 1), '1', ha='right'); q = C24[np.isclose(C24.overlap_rho, 0.9)].iloc[0]
        key(0, INK, 'F1 0.352', 'vs the reference'); key(1, c, 'F1 %.2f to %.2f' % (q.f1_vs_generating_min, q.f1_vs_generating_max), 'true graph, if $\\rho$ = 0.9')
# ---------- panel (a): the question behind the audit, with invented episodes (illustration, not data) ----------
A0 = top + 5.4; ax.text(0.5, A0 + 16.6, '(a)', fontsize=7.0, fontweight='bold', ha='left', va='center')
ax.text(IX + 3.4, A0 + 16.6, 'Does the logged order of two alarm types follow the expert graph?', fontsize=6.3, fontweight='bold', va='center', zorder=8); T(99.5, A0 + 16.6, 'illustration with invented episodes', fs=5.2, ha='right')
box(LANE, A0, 99.5 - LANE, 14.6, PAPER, PAPER, lw=0, z=1, r=1.2)
for x, t, sub in ((IX, 'EXPERT GRAPH', ''), (LX + 1.7, 'ALARM LOG', 'four episodes'), (RX, 'LOGGED ORDER', '')):
    ax.text(x, A0 + 12.5, t, fontsize=5.6, fontweight='bold', color=MUTED, ha='left', va='center', zorder=8)
    if sub: T(x + 12.0, A0 + 12.5, sub, fs=5.2)
ax.plot(45.5, A0 + 12.55, 'o', ms=3.4, color=INK, zorder=8); T(46.6, A0 + 12.5, 'parent type', fs=5.2); ax.plot(56.0, A0 + 12.55, 's', ms=3.0, mfc='white', mec=INK, mew=0.9, zorder=8); T(57.1, A0 + 12.5, 'child type', fs=5.2)
ex = (('A', 'B', (1, 1, 1, 0), BLUE, True, 'parent first in 3 of 4', 'order agrees with the expert graph'), ('C', 'D', (0, 0, 1, 0), VERM, False, 'child first in 3 of 4', 'order contradicts the expert graph'))
for k, (p_, c_, pat, col, ok, a_, b_) in enumerate(ex):
    yy = A0 + 8.3 - k * 5.4
    ax.add_patch(Circle((IX + 2.4, yy), 1.35, color=INK, lw=0, zorder=6)); ax.text(IX + 2.4, yy - 0.05, p_, color='white', fontsize=5.6, fontweight='bold', ha='center', va='center', zorder=8)
    ax.add_patch(Rectangle((IX + 9.4, yy - 1.25), 2.5, 2.5, fc='white', ec=INK, lw=0.9, zorder=6)); ax.text(IX + 10.65, yy - 0.05, c_, fontsize=5.6, fontweight='bold', ha='center', va='center', zorder=8); arrow((IX + 4.1, yy), (IX + 9.1, yy), INK, 0.9)
    x0, x1 = LX + 1.7, 66.0; line([x0, x1 - 1.5], [yy, yy], GREY, 0.6, z=2); ax.add_patch(FancyArrowPatch((x1 - 1.6, yy), (x1, yy), arrowstyle='-|>', mutation_scale=5, lw=0.6, color=GREY, shrinkA=0, shrinkB=0, zorder=2))
    for e, pf in enumerate(pat):
        xa = x0 + 1.2 + e * 11.0; cc = BLUE if pf else VERM; box(xa, yy - 1.7, 8.4, 3.4, cc, SOFT[cc], lw=0.5, z=4, r=0.5); xp, xc = (xa + 2.4, xa + 6.0) if pf else (xa + 6.0, xa + 2.4)
        ax.plot(xp, yy, 'o', ms=3.8, color=INK, mec='white', mew=0.4, zorder=6); ax.plot(xc, yy, 's', ms=3.4, mfc='white', mec=INK, mew=0.9, zorder=6)
    ax.add_patch(Circle((RX + 1.2, yy), 1.05, color=col, lw=0, zorder=8)); mark(RX + 1.2, yy, ok, 'white', s=0.46, lw=0.9)
    ax.text(RX + 3.2, yy + 0.85, a_, fontsize=FS_C, fontweight='bold', va='center', zorder=8); T(RX + 3.2, yy - 0.95, b_, fs=FS_S)
T(66.6, A0 + 8.3 + 1.4, 'time', fs=5.0, ha='right')
out = sys.argv[1] if len(sys.argv) > 1 else None
if out: fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
else: fig.savefig(OUT + 'fig_occ_schema.pdf'); fig.savefig(OUT.replace('figs/', 'figs_600dpi/') + 'fig_occ_schema.png', dpi=600)
print('ok', round(H, 2))
