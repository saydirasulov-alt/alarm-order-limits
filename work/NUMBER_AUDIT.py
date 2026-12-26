"""Audit: every number of the revision experiments quoted in the manuscript is recomputed from the result files and searched in the LaTeX source.
Usage: python3 NUMBER_AUDIT.py <revised.tex>"""
import sys, re, numpy as np, pandas as pd
T = open(sys.argv[1], encoding='utf-8').read() + '\n' + (lambda p: (open(__import__('os').path.join(__import__('os').path.dirname(p) or '.', 'A2_supplementary.tex'), encoding='utf-8').read() if __import__('os').path.exists(__import__('os').path.join(__import__('os').path.dirname(p) or '.', 'A2_supplementary.tex')) else ''))(sys.argv[1]); T2 = re.sub(r'\s+', ' ', T); res = []
def chk(name, strings):
    for st in strings if isinstance(strings, (list, tuple)) else [strings]:
        ok = st in T2; res.append((name, st, ok))
f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'
a = pd.read_csv('G28_A_results.csv'); b = pd.read_csv('G29_results.csv'); base = a[a.kind == 'none'].iloc[0]
c = a[a.kind == 'constructed'].set_index('B'); cb = b[b.kind == 'constructed'].set_index('B')
chk('G28 baseline order', f'{int(base.parent_first)} are parent-first and {int(base.child_first)} reversed'); chk('G28 testable', f'of {int(base.testable_base)} testable expert edges')
chk('G28/29 THP constructed', [f3(base.THP_F1), f'{cb.loc[10,"THP_F1"]:.3f} at 10', f'{cb.loc[15,"THP_F1"]:.3f} at 15', f'{c.loc[30,"THP_F1"]:.3f} at 30', f'{cb.loc[60,"THP_F1"]:.3f} at 60', f'{c.loc[120,"THP_F1"]:.3f} at 120', f'{c.loc[600,"THP_F1"]:.3f} at 600'])
chk('G28 THP dir', f'from {base.THP_dir:.2f} to {c.loc[30,"THP_dir"]:.2f}, {c.loc[120,"THP_dir"]:.2f} and {c.loc[600,"THP_dir"]:.2f}')
chk('G29 order 10s', f'leaves {int(cb.loc[10,"parent_first"])} edges parent-first and {int(cb.loc[10,"child_first"])} child-first')
chk('G28 order 30/120/600', [f'({int(c.loc[30,"parent_first"])} against {int(c.loc[30,"child_first"])})', f'child-first edges number {int(c.loc[120,"child_first"])} and {int(c.loc[600,"child_first"])} against {int(c.loc[120,"parent_first"])} parent-first'])
bb = b.set_index(['kind', 'B', 'seed']); ptr = [bb.loc[('none', 0, 0), 'PTR_F1']] + [cb.loc[B, 'PTR_F1'] for B in (10, 15, 30, 60, 120, 600)]
chk('G29 PTR constructed', f'falls from {ptr[0]:.3f} to {ptr[1]:.3f}, {ptr[2]:.3f}, {ptr[3]:.3f}, {ptr[4]:.3f}, {ptr[5]:.3f} and {ptr[6]:.3f}')
r = a[a.kind == 'random'].groupby('B'); m = r.THP_F1.agg(['mean', 'min', 'max'])
chk('G28 THP random', [f'{m.loc[30,"mean"]:.2f} at 30\\,s (range {m.loc[30,"min"]:.2f}--{m.loc[30,"max"]:.2f})', f'{m.loc[120,"mean"]:.2f} at 120\\,s ({m.loc[120,"min"]:.2f}--{m.loc[120,"max"]:.2f})', f'{m.loc[600,"mean"]:.2f} at 600\\,s ({m.loc[600,"min"]:.2f}--{m.loc[600,"max"]:.2f})'])
pr = b[b.kind == 'random'].groupby('B').PTR_F1.mean(); chk('G29 PTR random', f'to {pr[30]:.2f}, {pr[120]:.2f} and {pr[600]:.2f}')
om = r.OTH_F1.mean(); chk('G28 OTH vs THP random', f'mean F1 of {om[120]:.2f} and {om[600]:.2f} at 120 and 600\\,s against {m.loc[120,"mean"]:.2f} and {m.loc[600,"mean"]:.2f} for THP')
oth_c = [cb.loc[10, 'OTH_F1'], cb.loc[15, 'OTH_F1'], c.loc[30, 'OTH_F1'], cb.loc[60, 'OTH_F1'], c.loc[120, 'OTH_F1']]; chk('G28/29 OTH constructed <=120', f'{min(oth_c):.3f}--{max(oth_c):.3f} under the constructed shift up to 120'); chk('G28 OTH 600', f'({c.loc[600,"OTH_F1"]:.3f})')
oo = a[(a.kind == 'random')]; lo = oo[oo.B > 30].OTH_F1; chk('G28 OTH random others', f'between {lo.min():.2f} and {lo.max():.2f} in the other random logs'); chk('G28 OTH random 30 all equal baseline', 'at 0.336 in all five random logs at 30') if (oo[oo.B == 30].OTH_F1.round(3) == 0.336).all() else res.append(('G28 OTH random 30', 'not all 0.336', False))
non = [c.loc[30, 'OTHno_F1'], cb.loc[60, 'OTHno_F1'], c.loc[120, 'OTHno_F1'], c.loc[600, 'OTHno_F1']]; chk('G28 OTHno', f'falls to {non[0]:.3f} at 30\\,s and to {min(non[1:]):.2f}--{max(non[1:]):.2f} from 60')
sh = a[a.kind != 'none']; n9 = int((sh.off_r >= 0.9).sum()); w = int(((sh.OTH_F1 - base.OTH_F1).abs() <= 0.05).sum()); chk('G28 P3', [f'in {["zero","one","two"][n9] if n9<3 else n9} of {len(sh)} logs', f'in {w} of {len(sh)}'])
rr = a[a.kind == 'random'].groupby('B').off_r.mean(); chk('G28 off_r means', f'(means {rr[30]:.2f}, {rr[120]:.2f} and {rr[600]:.2f} at 30, 120 and 600')
B_ = pd.read_csv('G28_B_results.csv'); B_ = B_[B_.kind != 'none']; chk('G28 B P4', f'met in {int((B_.off_r >= 0.9).sum())} of {len(B_)} microwave logs')
for net, s30, s120 in (('25V', None, None),):
    x = B_[B_.network == '25V']; chk('G28 B 25V', [f'correlation {x[x.B==30].off_r.min():.3f}--{x[x.B==30].off_r.max():.3f}', f'correlation {x[x.B==120].off_r.min():.2f}--{x[x.B==120].off_r.max():.2f}'])
x = B_[B_.network == '24V']; chk('G28 B 24V', f'the correlation is {x[x.B==30].off_r.min():.2f}--{x[x.B==30].off_r.max():.2f} and {x[x.B==120].off_r.min():.2f}--{x[x.B==120].off_r.max():.2f}')
nb = b[b.kind != 'none']; q = nb[nb.B <= 120]; chk('G29 NPHC', [f'{bb.loc[("none",0,0),"NPHC_F1"]:.3f} at baseline, {nb.NPHC_F1.min():.2f}--{nb.NPHC_F1.max():.2f} over all {len(nb)} shifted logs', f'in only {int((q.NPHC_corr_base >= 0.9).sum())} of the {len(q)} logs'])
L = pd.read_csv('G29_lags.csv').lag.values; pe = pd.read_csv('G29_lags.csv').groupby(['parent', 'child']).lag.median()
chk('G29 lags', [f'median of {np.median(L):.0f}\\,s and a 90th percentile of {np.percentile(L,90):.0f}', f'{100*(np.abs(L)<=30).mean():.0f}\\% are within 30', f'range from {pe.min():.0f} to {pe.max():.0f}'])
ga = pd.read_csv('G32_a_results.csv').set_index('B'); gb = pd.read_csv('G32_b_results.csv').set_index(['delta', 'B'])
chk('G32', [f'({int(ga.loc[30,"parent_first"])} parent-first and {int(ga.loc[30,"child_first"])} reversed edge at 30\\,s, {int(ga.loc[120,"parent_first"])} and {int(ga.loc[120,"child_first"])} at 120', f'rises to {ga.loc[30,"THP_F1"]:.3f} at 30', f'it is {ga.loc[120,"THP_F1"]:.3f}', f'from {gb.loc[(0.01,0),"THP_F1"]:.3f} to {gb.loc[(0.01,30),"THP_F1"]:.3f} and from {gb.loc[(1.0,0),"THP_F1"]:.3f} to {gb.loc[(1.0,30),"THP_F1"]:.3f}'])
g = pd.read_csv('G33_results.csv').set_index(['kind', 'B', 'seed']); n0 = g.loc[('none', 0, 0)]; c30 = g.loc[('constructed', 30, 0)]; c120 = g.loc[('constructed', 120, 0)]; r1 = g.loc[('random', 30, 400)]; r2 = g.loc[('random', 30, 401)]
chk('G33', [f'{int(n0.events):,}'.replace(',', ',') + ' alarms', f'{int(n0.parent_first)} of {int(n0.testable)} testable edges are parent-first and {int(n0.child_first)} reversed', f'reaches F1 {n0.THP_F1:.3f}', f'to {int(c30.parent_first)} against {int(c30.child_first)} at 30\\,s and to {int(c120.parent_first)} against {int(c120.child_first)} at 120', f'lowers THP to {c30.THP_F1:.3f} and {c120.THP_F1:.3f}', f'lower it to {r1.THP_F1:.3f} and {r2.THP_F1:.3f}', f'stays at {c30.OTH_F1:.3f} at 30\\,s and falls to {c120.OTH_F1:.3f}'])
h = pd.read_csv('G12/G30_cheap_results.csv'); tot0 = h[h.kind == 'none'].forward.sum(); c1 = h[(h.kind == 'constructed') & (h.B == 120)]
chk('G30 totals', f'turns {int(tot0)} forward verdicts into {int(c1.forward.sum())} forward and {int(c1.reversed.sum())} reversed')
for k in (1, 2, 3, 5):
    x = h[h.dataset == k].set_index(['kind', 'B', 'seed']); u = x.loc[('none', 0, 0)]; d30 = x.loc[('constructed', 30, 0)]; d120 = x.loc[('constructed', 120, 0)]
    for st in (f'{int(u.forward)} / {int(u.reversed)}', f'{int(d30.forward)} / {int(d30.reversed)}', f'{int(d120.forward)} / {int(d120.reversed)}', f'{u.PTR_F1:.3f}', f'{d30.PTR_F1:.3f}', f'{d120.PTR_F1:.3f}', f'{u.lag_median:.0f} / {u.lag_p90:.0f}'): chk(f'G30 CSL{k} table', st)
drop = [(1 - h[(h.dataset == k) & (h.kind == 'constructed') & (h.B == 30)].forward.iloc[0] / h[(h.dataset == k) & (h.kind == 'none')].forward.iloc[0]) for k in (1, 2, 3, 5)]; chk('G30 30 s drop', f'fall by {100*min(drop):.0f}\\% to {100*max(drop):.0f}\\%')
p120 = h[(h.kind == 'constructed') & (h.B == 120)].PTR_F1; p0 = h[h.kind == 'none'].PTR_F1; chk('G30 PTR range', f'from F1 {p0.min():.2f}--{p0.max():.2f} to {p120.min():.2f}--{p120.max():.2f}')
o30 = pd.read_csv('G12/G30_oth_results.csv'); sh = o30[o30.kind != 'none']; bs = o30[o30.kind == 'none'].set_index('dataset')
chk('G30 OTH range', f'F1 {sh.OTH_F1.min():.2f}--{sh.OTH_F1.max():.2f} in all sixteen shifted logs')
assert len(sh) == 16 and max(abs(r.OTH_F1 - bs.loc[r.dataset, 'OTH_F1']) for r in sh.itertuples()) < 0.01
chk('G30 OTH rmse', f'root-mean-square error of {sh.offset_rmse_s.min():.1f} to {sh.offset_rmse_s.max():.1f}')
c12 = sh[(sh.kind == 'constructed') & (sh.B == 120)].OTHno_F1; rn = sh[sh.kind == 'random'].OTHno_F1
chk('G30 OTHno', [f'falls to {c12.min():.2f}--{c12.max():.2f} under the constructed shift at 120', f'to {rn.min():.2f}--{rn.max():.2f} under random offsets'])
for k in (1, 2, 3, 5):
    for kind, B in (('none', 0), ('constructed', 30), ('constructed', 120)):
        r_ = o30[(o30.dataset == k) & (o30.kind == kind) & (o30.B == B)].iloc[0]; chk(f'G30 OTH table CSL{k} {kind}{B}', [f'{r_.OTH_F1:.3f}', f'{r_.OTHno_F1:.3f}'])
t30 = pd.read_csv('G12/G30_thp_results.csv'); assert len(t30) == 20 and t30.converged.all() and t30[t30.compared > 0].trace_identical.all()
tg = lambda k, kind, B: t30[(t30.dataset == k) & (t30.kind == kind) & (t30.B == B)]
tb = [tg(k, 'none', 0).THP_F1.iloc[0] for k in (1, 2, 3, 5)]; t3 = [tg(k, 'constructed', 30).THP_F1.iloc[0] for k in (1, 2, 3, 5)]; t12 = [tg(k, 'constructed', 120).THP_F1.iloc[0] for k in (1, 2, 3, 5)]; trn = t30[t30.kind == 'random'].THP_F1
chk('G30 THP ranges', [f'from {min(tb):.2f}--{max(tb):.2f} on the unshifted logs to {min(t3):.2f}--{max(t3):.2f} under the constructed shift at 30', f'to {min(t12):.2f}--{max(t12):.2f} at 120', f'and to {trn.min():.2f}--{trn.max():.2f} under random offsets'])
dd = [a - b for a, b in zip(tb, t12)]; chk('G30 THP drop', f'converged THP falls by {min(dd):.2f}--{max(dd):.2f} at 120')
rr = {1: 97, 2: 150, 3: 65, 5: 93}; tpc = lambda k, kind, B: int(round(tg(k, kind, B).THP_F1.iloc[0] * (tg(k, kind, B).THP_edges.iloc[0] + rr[k]) / 2))
chk('G30 THP tp', ['contain only ' + ', '.join(str(tpc(k, 'constructed', 120)) for k in (1, 2, 3)) + f' and {tpc(5, "constructed", 120)} of the 97, 150, 65 and 93 reference edges', 'against ' + ', '.join(str(tpc(k, 'none', 0)) for k in (1, 2, 3)) + f' and {tpc(5, "none", 0)} on the unshifted logs'])
e12 = t30[(t30.kind == 'constructed') & (t30.B == 120)].THP_edges; chk('G30 THP sizes', f'({e12.min()} to {e12.max()} edges at 120')
chk('G30 OTH tp', 'still ranks ' + ', '.join(str(int(round(o30[(o30.dataset == k) & (o30.kind == 'constructed') & (o30.B == 120)].OTH_F1.iloc[0] * rr[k]))) for k in (1, 2, 3)) + f' and {int(round(o30[(o30.dataset == 5) & (o30.kind == "constructed") & (o30.B == 120)].OTH_F1.iloc[0] * 93))} of them')
for k in (1, 2, 3, 5):
    for kind, B in (('none', 0), ('constructed', 30), ('constructed', 120)): chk(f'G30 THP table CSL{k} {kind}{B}', f'{tg(k, kind, B).THP_F1.iloc[0]:.3f}')
x3 = tg(3, 'none', 0).iloc[0]; chk('G30 fast', [f'the same {x3.THP_edges} edges, in {x3.THP_secs}', f'({t30[t30.compared > 0].compared.min()} to {t30.compared.max()} iterations)', ('eleven conditions' if (t30.compared > 0).sum() == 11 else 'XX'), ('the other nine' if (t30.compared == 0).sum() == 9 else 'XX')])
sf = o30[o30.kind != 'none'].offset_rmse_single_fit_s.astype(float); chk('G30 single-fit rmse', f'by {sf.min():.1f} to {sf.max():.1f}')
import json as _j, glob as _g
_b = [np.array(_j.load(open(f))['offsets_estimated']) for f in _g.glob('G12/G30_oth_json/*') if _j.load(open(f))['kind'] == 'none']; _r = [float(np.sqrt(np.mean((x - x.mean()) ** 2))) for x in _b]; assert len(_b) == 4
chk('G30 unshifted offsets', f'offsets of {min(_r):.1f} to {max(_r):.1f}')
_l = pd.read_csv('G29_lags.csv'); chk('G29 lag count', f'({len(_l)} lags)')
g37b = pd.read_csv('G37B_results.csv'); _rb = np.random.default_rng(3702); assert len(g37b) == 40 and (g37b.OTH_F1_k38 - g37b.OTH_F1_G37).abs().max() < 1e-12
def _cib(x): b = [_rb.choice(x, len(x)).mean() for _ in range(10000)]; return x.mean(), np.quantile(b, .025), np.quantile(b, .975)
_sg = lambda v: ('$-$' if v <= -0.0005 else '') + f'{abs(v):.3f}'
for _B in (10, 30):
    _q = g37b[g37b.B == _B]; _d = _cib((_q.OTH_F1_kTHP - _q.THP_F1).values); G37B_TXT = globals().setdefault('G37B_TXT', {}); G37B_TXT[_B] = f'{_sg(_d[0])} ({_sg(_d[1])} to {_sg(_d[2])})'
    chk(f'G37b B={_B}', [G37B_TXT[_B]])
chk('G37b sizes', [f"{int((g37b[g37b.B == 10].THP_edges == 38).sum())} and {int((g37b[g37b.B == 30].THP_edges == 38).sum())} of twenty"])
g40 = pd.read_csv('G40_results.csv'); _r40 = np.random.default_rng(40); assert len(g40) == 120 and g40.seed.between(610, 619).all()
def _ci40(x): b = [_r40.choice(x, len(x)).mean() for _ in range(10000)]; return x.mean(), np.quantile(b, .025), np.quantile(b, .975)
_g40 = {}
for _n, _q in g40.groupby('network'):
    _w = _q.pivot_table(index=['res', 'seed'], columns='oth_offsets', values='F1')
    for _r in (1.0, 10.0, 60.0): _a = _w.loc[_r]; _g40[(_n[:3], _r)] = (_ci40(_a[0].values), _ci40(_a[1].values), _ci40((_a[1] - _a[0]).values))
_s40 = lambda v: ('$-$' if v <= -0.0005 else '') + f'{abs(v):.3f}'
chk('G40 without', [', '.join(f'{_g40[("24V", r)][0][0]:.3f}' for r in (1.0, 10.0))  + f' and {_g40[("24V", 60.0)][0][0]:.3f} on 24V', ', '.join(f'{_g40[("25V", r)][0][0]:.3f}' for r in (1.0, 10.0)) + f' and {_g40[("25V", 60.0)][0][0]:.3f} on 25V'])
chk('G40 with', [f'lowers F1 to {_g40[("24V", 10.0)][1][0]:.3f} and {_g40[("25V", 10.0)][1][0]:.3f}', f'({_g40[("24V", 60.0)][1][0]:.3f} and {_g40[("25V", 60.0)][1][0]:.3f} with the term)', f'raises F1 to {_g40[("24V", 1.0)][1][0]:.3f} and {_g40[("25V", 1.0)][1][0]:.3f}'])
chk('G40 diff', [' and '.join(f'{_s40(_g40[(n, 10.0)][2][0])} ({_s40(_g40[(n, 10.0)][2][1])} to {_s40(_g40[(n, 10.0)][2][2])})' for n in ('24V', '25V'))])
res.append(('G40 predictions', 'P22-P24', all(_g40[(n, 10.0)][0][0] - _g40[(n, 1.0)][0][0] <= 0.02 and _g40[(n, 60.0)][0][0] - _g40[(n, 10.0)][0][0] <= 0.02 and _g40[(n, 10.0)][2][0] <= -0.05 and _g40[(n, 10.0)][2][2] < 0 and abs(_g40[(n, 60.0)][2][0]) < 0.03 for n in ('24V', '25V'))))
g38 = pd.read_csv('G38_results.csv'); _r8 = np.random.default_rng(38); assert len(g38) == 259
def _ci8(x): b = [_r8.choice(x, len(x)).mean() for _ in range(10000)]; return x.mean(), np.quantile(b, .025), np.quantile(b, .975)
for (_n, _a, _l), _q in g38.groupby(['network', 'artefact', 'level']):
    _m = _ci8(_q.F1.values); chk(f'G38 {_n[:3]} {_a} {_l:g}', [f'{_m[0]:.3f} [{_m[1]:.3f}, {_m[2]:.3f}]'])
_m8 = g38.groupby(['network', 'artefact', 'level']).F1.mean(); chk('G38 lowest cell', [f'the lowest mean is {_m8.min():.2f}', f'lowest mean at any level is {_m8.min():.2f}', f'lowest mean {_m8.min():.2f}']); res.append(('G38 lowest cell above 0.42', 'P21', _m8.min() > 0.42))
_u8 = _m8.unstack(0); _f8 = lambda a, l: ' and '.join(f'{v:.2f}' for v in _u8.loc[(a, l)].values)
chk('G38 text', [f"lower it to {_f8('repeats', 3.0)}", f"give {_f8('res', 10.0)}", f"({_f8('res', 60.0)})", f"at {min(_u8.loc[(a, l)].min() for a, l in (('bursty', 1.5), ('kernel', 1.5), ('res', 1.0))):.2f} or above"])
g39 = pd.read_csv('G39_results.csv')
for _n, _q in g39.groupby('network'):
    _e = int(_q.edges.iloc[0]); _D = int(_q.longest_path.iloc[0]); _v = dict(zip(_q.q, _q.phi))
    chk(f'G39 {_n}', [f'{_n} ({_e}, {_D}) & ' + ' & '.join(f'{_v[k]} ({100 * _v[k] / _e:.0f}\\%)' for k in (1, 2, 3, 4, 5)) + f' & {_v[_D - 1]} & {_v[_D]}'])
chk('G39 text', ['43 of 69, 92 of 137 and 97 of 148', '78--81\\%', '62--67\\%', '86--88\\%'])
g37 = pd.read_csv('G37_results.csv'); _rg = np.random.default_rng(37)
def _ci(x): b = [_rg.choice(x, len(x)).mean() for _ in range(10000)]; return x.mean(), np.quantile(b, .025), np.quantile(b, .975)
for _B in (10, 30):
    _g = g37[g37.B == _B]; assert len(_g) == 20; _o = _ci(_g.OTH_F1.values); _t = _ci(_g.THP_F1.values); _d = _ci(_g['diff'].values)
    chk(f'G37 B={_B}', [f'{_o[0]:.3f} ({_o[1]:.3f}--{_o[2]:.3f})', f'$-${abs(_d[0]):.3f} ($-${abs(_d[1]):.3f} to $-${abs(_d[2]):.3f})'])
g26 = pd.read_csv('G26_results.csv')
for n in ('24V_439N_Microwave', '25V_474N_Microwave'):
    for cf, col in (('A_base', 'F1_vs_generating'), ('A_all4', 'F1_vs_generating'), ('B_all4_p30', 'F1_vs_expert'), ('B_all4_p30', 'F1_vs_generating')): chk(f'G26 {n[:3]} {cf} {col[6:]}', f2(g26[(g26.network == n) & (g26.config == cf)][col].mean()))
e = pd.read_csv('G27_results_edges.csv'); chk('G27', [f'{int(((e.gridded=="parent")&e.child_first).sum())} of {int((e.gridded=="parent").sum())} with a gridded parent', f'{int(((e.gridded=="child")&e.child_first).sum())} of {int((e.gridded=="child").sum())} with a gridded child'])
c31 = pd.read_csv('G31_results.csv').set_index(['network', 'B']); chk('G31', [f'{int(c31.loc[("18V",10),"both"])} of the {int(c31.loc[("18V",10),"testable"])} testable edges of 18V, {int(c31.loc[("24V",10),"both"])} of {int(c31.loc[("24V",10),"testable"])} on 24V and {int(c31.loc[("25V",10),"both"])} of {int(c31.loc[("25V",10),"testable"])} on 25V', f'the numbers are {int(c31.loc[("18V",60),"both"])}, {int(c31.loc[("24V",60),"both"])} and {int(c31.loc[("25V",60),"both"])}'])
s5 = pd.read_csv('G35_results.csv').set_index(['network', 'kind', 'B', 'seed']); v = lambda n, k, B: f"{s5.loc[(n, k, B, 0), 'SHP_F1']:.3f}"
chk('G35 18V text', f"falls from {v('18V','none',0)} to {v('18V','constructed',10)}, {v('18V','constructed',30)} and {v('18V','constructed',120)}")
chk('G35 microwave text', [f"from {v('24V','none',0)} to {v('24V','constructed',30)} (24V) and from {v('25V','none',0)} to {v('25V','constructed',30)} (25V)", f"raises it to {v('24V','aligned',30)} and {v('25V','aligned',30)}"])
for n in ('18V', '24V', '25V'):
    for k, B in (('none', 0), ('constructed', 10), ('constructed', 30), ('constructed', 120), ('aligned', 30), ('aligned', 120)): chk(f'G35 table {n} {k}{B}', v(n, k, B))
    for B in (30, 120):
        x = pd.read_csv('G35_results.csv'); x = x[(x.network == n) & (x.kind == 'random') & (x.B == B)].SHP_F1; chk(f'G35 table {n} random{B}', f'{x.mean():.2f} ({x.min():.2f}--{x.max():.2f})')
g6 = pd.read_csv('G36_results.csv'); rng6 = np.random.default_rng(36)
for B, extra in ((10, []), (30, a[(a.kind == 'random') & (a.B == 30)].THP_F1.tolist())):
    x = np.r_[np.array(extra), g6[g6.B == B].THP_F1.values]; bt = [rng6.choice(x, len(x)).mean() for _ in range(10000)]; lo, hi = np.percentile(bt, [2.5, 97.5])
    res.append((f'G36 B{B} n', str(len(x)), len(x) == 20)); chk(f'G36 B{B}', [f'{x.mean():.3f}', f'{lo:.3f}--{hi:.3f}'])
g34 = open('G34_ROBUST.md').read(); chk('G34 gaps', ['19/3, 17/2 and 14/3', '11/9, 9/9 and 8/7']); res.append(('G34 file gaps', 'rows', all(t in g34 for t in ('| 300 | 37 | 19/3 | 15/5 | 11/9 | 6/12 | 34 |', '| 1200 | 42 | 14/3 | 11/5 | 8/7 | 2/13 | 34 |'))))
res.append(('G34 file rho', 'rows', all(t in g34 for t in ('| 24V | 25, 3.0 | 24, 3.0 | 14, 2.0 |', '| 25V | 33, 3.0 | 27, 2.0 | 20, 2.0 |')))); chk('G34 rho text', '(24V: 3.0, 3.0, 2.0; 25V: 3.0, 2.0, 2.0)'); chk('G34 edges', '38 edges unshifted, 39 at 30\\,s, 33 at 120')
bad = [x for x in res if not x[2]]; print(f'checked {len(res)} quoted values; not found in the manuscript: {len(bad)}')
for n, st, ok in bad: print('  MISSING:', n, '|', st)
