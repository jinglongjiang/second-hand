# Five-seed (42,47,48,49,50) evidence pack for the VIV letter. Read-only on all inputs; prints to stdout.
# Run: /path/to/work/miniconda3/envs/sarl-env/bin/python five_seed.py > five_seed.out
# Every bootstrap uses a fresh np.random.default_rng(0), B=10000, so each number is order-independent.
import re, json, glob, pickle, os
import numpy as np
from scipy import stats

SEEDS = [42, 47, 48, 49, 50]
N, B = 500, 10000
R = '/path/to/work/repro2/'
D4 = '/media/abc/D/3060/4090/path/to/work/repro2/'
DS = '/media/abc/D/3060/school/path/to/work/'
NAMES = ['success', 'collision', 'timeout']
r2 = lambda x: round(float(x) + 1e-9, 2)  # half-up for exact .xx5 ties from integer counts


def ms(x, f='%.2f'):
    return (f + '±' + f) % (np.mean(x), np.std(x, ddof=1))


def log_outcomes(path, n=N, offset=0, out=None):
    """0/1/2 = S/C/T per case from the last 'Collision cases:' / 'Timeout cases:' lines (case ids local to the file)."""
    t = open(path).read()
    o = np.zeros(N, int) if out is None else out
    for k, key in ((1, 'Collision'), (2, 'Timeout')):
        m = re.findall(key + r' cases:([ \d]*)', t)
        ids = [int(x) for x in m[-1].split()] if m else []
        o[[offset + i for i in ids if i < n]] = k
    return o


def nav_time(path):
    return float(re.findall(r'TEST +has success rate: .*?nav time: ([\d.]+)', open(path).read())[-1])


def cnt(o):
    return tuple(int((o == k).sum()) for k in range(3))


def wilcoxon_exact(d):
    d = np.round(np.asarray(d, float), 9)
    if np.any(d == 0):  # zero differences: plain enumeration is not defined; report n/a
        return np.nan, np.nan
    r = stats.rankdata(np.abs(d))
    W = min(r[d > 0].sum(), r[d < 0].sum())
    signs = np.array(np.meshgrid(*[[0, 1]] * len(d))).reshape(len(d), -1).T  # all 2^n sign patterns
    Wpos = signs @ r
    return W, (np.minimum(Wpos, r.sum() - Wpos) <= W + 1e-12).mean()


def paired(a, b, label, unit='pp'):
    """a, b: per-seed values (same seed order). Prints a-b mean, joint seed bootstrap CI, exact Wilcoxon, paired t."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    W, pw = wilcoxon_exact(d)
    t = stats.ttest_rel(a, b)
    print('  %-34s per-seed %s | mean %+.2f %s, seed-bootstrap 95%% CI [%+.2f, %+.2f], Wilcoxon W=%g exact p=%.4f, paired t=%.3f p=%.4f'
          % (label, ' '.join('%+.2f' % x for x in d), d.mean(), unit, lo, hi, W, pw, t.statistic, t.pvalue))
    return dict(d=d, mean=d.mean(), ci=(lo, hi), W=W, pw=pw, pt=t.pvalue)


def case_boot(Ma, Mb, k):
    """Case-level paired bootstrap: per-case mean over seeds of 1[outcome==k] (a minus b), resample the 500 cases."""
    d = (Ma == k).mean(0) - (Mb == k).mean(0)
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, N, (B, N))].mean(1) * 100
    return d.mean() * 100, np.percentile(bs, [2.5, 97.5])


# ======================================================================= 1. per-seed SARL / VIV
print('=' * 100 + '\n1. Main setting (20 humans, robot invisible), cases 0-499, per seed\n' + '=' * 100)
BASE = {42: 'bidrun/runs/xcheck-base42.test.log', 47: 'at-eval/base-s47.log', 48: 'at-eval/base-s48.log',
        49: 'bidrun/heldout/base-s49.test.log',  # 1000-case run, only cases 0..499 kept (same as viv-vs-base-8.py)
        50: 'bidrun/runs/base-s50.test.log'}
BASE_TIME = {**BASE, 49: 'bidrun/runs/base-s49.test.log'}  # 500-case run: nav time of cases 0..499
VIV = {s: 'bidrun/runs/viv-s%d.test.log' % s for s in SEEDS}
EXP = {'SARL': {42: (393, 14, 93, 17.27), 47: (431, 15, 54, 16.75), 48: (410, 19, 71, 16.90), 49: (336, 34, 130, 17.73), 50: (384, 16, 100, 17.19)},
       'VIV': {42: (491, 7, 2, 14.11), 47: (488, 10, 2, 14.23), 48: (491, 4, 5, 14.86), 49: (488, 7, 5, 14.52), 50: (491, 7, 2, 14.89)}}
M, T = {}, {}
for g, src, tsrc in (('SARL', BASE, BASE_TIME), ('VIV', VIV, VIV)):
    M[g] = np.array([log_outcomes(R + src[s]) for s in SEEDS])
    T[g] = np.array([nav_time(R + tsrc[s]) for s in SEEDS])
    for s, o, t in zip(SEEDS, M[g], T[g]):
        assert 'exit=0' in open(R + tsrc[s]).read()
        assert cnt(o) + (t,) == EXP[g][s], (g, s, cnt(o), t)
        print('%-4s s%-3d S/C/T %d/%d/%d  time(success) %.2f s   [%s%s]' % (g, s, *cnt(o), t, src[s],
              '' if src[s] == tsrc[s] else '; time from ' + tsrc[s]))
# SARL s49: the 500-case log must agree case-by-case with cases 0..499 of the 1000-case log
o49 = log_outcomes(R + 'bidrun/runs/base-s49.test.log')
assert (o49 == M['SARL'][SEEDS.index(49)]).all()
print('check: SARL s49 500-case log and 1000-case log cases 0-499 identical case by case (S/C/T %d/%d/%d); '
      '1000-case nav time %.2f is NOT used' % (*cnt(o49), nav_time(R + BASE[49])))
assert nav_time(R + BASE[49]) == 17.92

# ======================================================================= 2. five-seed summary + paired tests
print('\n' + '=' * 100 + '\n2. Five-seed summary (mean ± sample SD) and paired tests (VIV minus SARL)\n' + '=' * 100)
rate = {g: {nm: (M[g] == k).mean(1) * 100 for k, nm in enumerate(NAMES)} for g in M}
for g in M:
    print('%-4s success %s %% | collision %s %% | timeout %s %% | time %s s' % (
        g, ms(rate[g]['success']), ms(rate[g]['collision']), ms(rate[g]['timeout']), ms(T[g])))
EXP2 = {'SARL': (78.16, 7.10, 3.92, 1.65, 17.92, 5.80, 17.17, 0.38), 'VIV': (97.96, 0.33, 1.40, 0.42, 0.64, 0.33, 14.52, 0.36)}
for g in M:
    got = tuple(r2(f(x)) for x in (rate[g]['success'], rate[g]['collision'], rate[g]['timeout'], T[g])
                for f in (np.mean, lambda v: np.std(v, ddof=1)))
    assert got == EXP2[g], (g, got)
print('check: matches baseline-table-draft.tex SARL 78.16±7.10/3.92±1.65/17.92±5.80/17.17±0.38 and VIV 97.96±0.33/1.40±0.42/0.64±0.33/14.52±0.36')
print('pooled counts: SARL %d/%d/%d, VIV %d/%d/%d (of 2500)' % (*cnt(M['SARL'].ravel()), *cnt(M['VIV'].ravel())))
assert cnt(M['SARL'].ravel()) == (1954, 98, 448) and cnt(M['VIV'].ravel()) == (2449, 35, 16)

print('\nPaired over seeds (n=5; exact Wilcoxon enumerates 2^5=32 sign patterns, so the smallest attainable two-sided p is 2/32=0.0625):')
P = {nm: paired(rate['VIV'][nm], rate['SARL'][nm], nm + ' (pp)') for nm in NAMES}
P['time'] = paired(T['VIV'], T['SARL'], 'time of successes (s)', 's')
assert r2(P['success']['mean']) == 19.80 and P['success']['W'] == 0 and abs(P['success']['pw'] - 0.0625) < 1e-12
try:  # independent cross-check of the enumeration (scipy >= 1.9 has an exact mode)
    sw = stats.wilcoxon(rate['VIV']['success'], rate['SARL']['success'], method='exact')
    assert abs(sw.pvalue - P['success']['pw']) < 1e-12
    print('  check: scipy.stats.wilcoxon(method="exact") p=%.4f agrees with enumeration' % sw.pvalue)
except TypeError:
    print('  (scipy has no exact Wilcoxon mode; enumeration only)')

print('\nCase-level paired bootstrap (per-case mean over the 5 seeds, resample 500 cases):')
for k, nm in enumerate(NAMES):
    m, (lo, hi) = case_boot(M['VIV'], M['SARL'], k)
    print('  %-9s VIV-SARL %+.2f pp, 95%% CI [%+.2f, %+.2f]' % (nm, m, lo, hi))
sv, sb = rate['VIV']['success'], rate['SARL']['success']
print('\nWorst VIV seed %.1f %% (s%d) vs SARL median %.1f %% -> worst VIV above SARL median: %s; best SARL seed %.1f %%'
      % (sv.min(), SEEDS[sv.argmin()], np.median(sb), sv.min() > np.median(sb), sb.max()))
assert (r2(sv.min()), r2(np.median(sb))) == (97.6, 78.6)

# ======================================================================= 3. mechanism
print('\n' + '=' * 100 + '\n3. Mechanism (test-time velocity replacement), bid-next/mech/runs/*.pkl, cases 0-499\n' + '=' * 100)
MD = R + 'bid-next/mech/runs/'


def ep_metrics(e):  # copied verbatim from bid-next/mech/analyze.py (analyze.py is not imported: it writes figures)
    p, g = e['pos'], np.array(e['goal'])
    d = np.hypot(*(p - g).T)
    away = np.diff(d) > 1e-6
    a = e['act']; mv = np.hypot(*a.T) > 0.05
    a2 = a[mv]
    rev = int(np.sum(np.sum(a2[1:] * a2[:-1], 1) < 0)) if len(a2) > 1 else 0
    return away.sum(), len(away), rev, d[-1]


def run_metrics(f):  # subset of analyze.py run_metrics (S/C/T/away/rev/time_S), same formulas
    eps = pickle.load(open(f, 'rb'))['eps']; n = len(eps)
    m = [ep_metrics(e) for e in eps]
    res = np.array([{'S': 0, 'C': 1, 'T': 2}[e['res']] for e in eps])
    return dict(S=(res == 0).mean(), C=(res == 1).mean(), T=(res == 2).mean(), n=n, res=res,
                away=sum(x[0] for x in m) / sum(x[1] for x in m), rev=np.mean([x[2] for x in m]),
                time_S=np.mean([e['time'] for e in eps if e['res'] == 'S']))


groups = [('base', c) for c in ('native', 'zero', 'fwd', 'rand')] + [('viv', 'native')]
MR = {gc: [run_metrics(MD + '%s-s%d-%s.pkl' % (gc[0], s, gc[1])) for s in SEEDS] for gc in groups}
col = lambda gc, k: np.array([r[k] for r in MR[gc]])
for gc in groups:
    assert all(r['n'] == N for r in MR[gc]), gc
# native rollouts must reproduce the test logs case by case (pkl episodes are cases 0..499 in order)
for g, gm in (('base', 'SARL'), ('viv', 'VIV')):
    for i, s in enumerate(SEEDS):
        assert (MR[(g, 'native')][i]['res'] == M[gm][i]).all(), (g, s)
print('check: base-native and viv-native pkl outcomes equal the section-1 test logs case by case (10/10 models)')
print('time of successes from pkl (exact): SARL %s ; VIV %s' % (
    ' '.join('%.3f' % x for x in col(('base', 'native'), 'time_S')), ' '.join('%.3f' % x for x in col(('viv', 'native'), 'time_S'))))
assert np.allclose(np.round(col(('base', 'native'), 'time_S'), 2), T['SARL']) and np.allclose(np.round(col(('viv', 'native'), 'time_S'), 2), T['VIV'])
print('check: pkl time of successes rounds to the test-log nav times for all 10 models (SARL s49 = %.3f)' % col(('base', 'native'), 'time_S')[3])

print('\n| model | success % | collision % | timeout % | away % | rev/episode |')
LBL = {('base', 'native'): 'SARL native', ('base', 'zero'): 'SARL v=0', ('base', 'fwd'): 'SARL v=fwd',
       ('base', 'rand'): 'SARL v=rand', ('viv', 'native'): 'VIV native'}
for gc in groups:
    print('| %-11s | %s | %s | %s | %s | %s |' % (LBL[gc], ms(col(gc, 'S') * 100), ms(col(gc, 'C') * 100), ms(col(gc, 'T') * 100),
                                                ms(col(gc, 'away') * 100), ms(col(gc, 'rev'))))
# main.tex tab:mech (1 decimal): success, timeout, away, rev  (mean, sd)
EXPM = {('base', 'native'): (78.2, 7.1, 17.9, 5.8, 23.1, 3.7, 6.6, 1.4), ('base', 'zero'): (95.6, 2.0, 2.1, 1.4, 14.3, 1.6, 2.3, 0.6),
        ('base', 'fwd'): (93.8, 3.4, 3.6, 3.0, 15.9, 2.5, 2.7, 1.2), ('base', 'rand'): (94.9, 3.0, 2.5, 1.6, 16.3, 2.3, 4.4, 1.7),
        ('viv', 'native'): (98.0, 0.3, 0.6, 0.3, 12.8, 0.8, 1.2, 0.1)}
for gc in groups:
    v = [col(gc, 'S') * 100, col(gc, 'T') * 100, col(gc, 'away') * 100, col(gc, 'rev')]
    got = tuple(round(float(f(x)), 1) for x in v for f in (np.mean, lambda y: np.std(y, ddof=1)))
    assert got == EXPM[gc], (gc, got, EXPM[gc])
print('check: all 20 mean±SD entries of main.tex tab:mech reproduced at 1 decimal')

print('\nPaired per seed (pp):')
pz = paired(col(('viv', 'native'), 'S') * 100, col(('base', 'zero'), 'S') * 100, 'success VIV minus SARL v=0')
for k, nm in (('S', 'success'), ('T', 'timeout'), ('away', 'away'), ('rev', 'rev')):
    sc = 1 if k == 'rev' else 100
    p = paired(col(('base', 'zero'), k) * sc, col(('base', 'native'), k) * sc, '%s SARL v=0 minus native' % nm, '' if k == 'rev' else 'pp')
    better = (p['d'] > 0) if k == 'S' else (p['d'] < 0)
    print('    -> seeds improved %d/5' % better.sum())
    if k == 'S':
        assert better.sum() == 5
for c in ('fwd', 'rand'):
    p = paired(col(('base', c), 'S') * 100, col(('base', 'native'), 'S') * 100, 'success SARL v=%s minus native' % c)
    print('    -> seeds improved %d/5' % (p['d'] > 0).sum())
assert np.allclose(pz['d'], [5.2, 0.6, 1.4, 3.8, 0.8])

# ======================================================================= 4. failure dissection
print('\n' + '=' * 100 + '\n4. VIV failure dissection (bid-next/dissect-viv), 5 seeds\n' + '=' * 100)
DD = R + 'bid-next/dissect-viv/'
rep = open(DD + 'report.md').read()
rows = {m.group(1): [int(x) for x in m.group(2).split('|')] for m in re.finditer(r'^\| (s\d+|合计) \|([\d |]+)\|\s*$', rep, re.M)}
tot = rows['合计']
assert [sum(rows['s%d' % s][i] for s in SEEDS) for i in range(5)] == tot
print('report.md table total: a=%d a*=%d b1=%d b2=%d c=%d -> collisions %d (a* %d / b1 %d / b2 %d), timeouts %d, total %d'
      % (*tot, sum(tot[:4]), tot[1], tot[2], tot[3], tot[4], sum(tot)))
assert tot == [0, 7, 20, 8, 16]
# the dissected cases must be exactly the VIV failures in the test logs
for line in open(DD + 'cases.txt'):
    s, rest = line.split(' ', 1)
    c, t = re.match(r'C([\d ]*)T([\d ]*)', rest).groups()
    o = M['VIV'][SEEDS.index(int(s))]
    assert sorted(map(int, c.split())) == list(np.where(o == 1)[0]) and sorted(map(int, t.split())) == list(np.where(o == 2)[0]), s
fv = cnt(M['VIV'].ravel())
print('check: cases.txt equals VIV test-log failure ids for 5/5 seeds; test logs give %d collisions + %d timeouts = %d VIV failures'
      % (fv[1], fv[2], fv[1] + fv[2]))
assert (fv[1], fv[2]) == (35, 16)

# ======================================================================= 5. other settings
print('\n' + '=' * 100 + '\n5. Other settings, 5 seeds, 500 cases each (bidrun/runs/{h10,vis}{nq,viv}-s*.test.log)\n' + '=' * 100)
EXPE = {'h10': ((98.00, 1.60, 0.40), (99.28, 0.64, 0.08)), 'vis': ((95.88, 3.16, 0.96), (96.12, 1.72, 2.16))}
for env, title in (('h10', '10 humans, robot invisible'), ('vis', '20 humans, robot visible')):
    E = {}
    for g in ('nq', 'viv'):
        fs = [R + 'bidrun/runs/%s%s-s%d.test.log' % (env, g, s) for s in SEEDS]
        for f in fs:
            assert 'exit=0' in open(f).read()
        E[g] = np.array([log_outcomes(f) for f in fs])
    print('%s:' % title)
    for g, lab in (('nq', 'SARL'), ('viv', 'VIV')):
        r = [(E[g] == k).mean(1) * 100 for k in range(3)]
        print('  %-4s per-seed %s | S/C/T %% %s / %s / %s | mean %.2f/%.2f/%.2f' % (
            lab, ' '.join('%d/%d/%d' % cnt(o) for o in E[g]), ms(r[0]), ms(r[1]), ms(r[2]), *[x.mean() for x in r]))
        assert tuple(r2(x.mean()) for x in r) == EXPE[env][g == 'viv'], (env, g)
    for k, nm in enumerate(NAMES):
        paired((E['viv'] == k).mean(1) * 100, (E['nq'] == k).mean(1) * 100, '%s VIV-SARL' % nm)
print('check: main.tex L114/L115 rows reproduced (98.00/1.60/0.40 vs 99.28/0.64/0.08; 95.88/3.16/0.96 vs 96.12/1.72/2.16)')

# ======================================================================= 6. baseline table rows
print('\n' + '=' * 100 + '\n6. baseline-table-draft.tex rows, 5 seeds, cases 0-499\n' + '=' * 100)


def json_run(f):
    d = json.load(open(f))
    cs = d['cases']
    assert [c['case'] for c in cs] == list(range(N)) and all(c['seed'] == 1000 + c['case'] for c in cs), f
    o = np.array([{'ReachGoal': 0, 'Collision': 1, 'Timeout': 2}[c['result']] for c in cs])
    if 'collision_cases' in d:  # CNPP summary fields must agree with per-case records
        assert sorted(d['collision_cases']) == list(np.where(o == 1)[0]) and sorted(d['timeout_cases']) == list(np.where(o == 2)[0]), f
        assert abs(d['nav_time'] - np.mean([c['terminal_time'] for c in cs if c['result'] == 'ReachGoal'])) < 1e-9, f
    return o, np.mean([c['terminal_time'] for c in cs if c['result'] == 'ReachGoal'])


def row(label, cnts, times, exp=None):
    c = np.array(cnts, float) / N * 100
    got = (ms(c[:, 0]), ms(c[:, 1]), ms(c[:, 2]), ms(times))
    print('  %-22s %s / %s / %s / %s   pooled %d/%d/%d' % (label, *got, *np.array(cnts).sum(0)))
    if exp:
        assert got == exp, (label, got, exp)
        print('  %-22s check: equals draft row' % '')


print('SARL / VIV: recomputed in sections 1-2 (78.16±7.10/3.92±1.65/17.92±5.80/17.17±0.38; 97.96±0.33/1.40±0.42/0.64±0.33/14.52±0.36)')

# CrowdNav++ (validation-selected checkpoint per seed), 4090 mirror on D:
CN = {42: '10000', 47: '06000', 48: '03000', 49: '03000', 50: '06000'}
cn = [json_run(D4 + 'cnpp-v2/runs-v2/s%d/val-select/test500-%s.json' % (s, CN[s])) for s in SEEDS]
for s, (o, t) in zip(SEEDS, cn):
    print('  CrowdNav++ s%d ckpt %s: %d/%d/%d time %.2f' % (s, CN[s], *cnt(o), t))
row('CrowdNav++ (valbest)', [cnt(o) for o, _ in cn], [t for _, t in cn], ('80.44±14.69', '11.64±2.80', '7.92±12.23', '16.15±2.54'))

# AEMCARL final checkpoint: s42/s47 full single-run logs; s48/49/50 combined from shard logs (case ids local to shard)
AR = DS + 'vivgen/aemcarl-fix1203/runs/'
SH = {48: 'shard-s48-final-*.log', 49: 'shard-s49-ep10000-*.log', 50: 'shard-s50-ep10000-*.log'}
ac, at = [], []
for s in SEEDS:
    assert open(AR + 'native-s%d.test.exit' % s).read().strip() == '0'
    if s in SH:
        o, cover, sw = np.full(N, -1), [], []
        for f in glob.glob(AR + SH[s]):
            off = int(re.search(r'-(\d+)\.log$', f).group(1)); k = len(re.findall(r'^i/k: \d+/\d+', open(f).read(), re.M))
            o[off:off + k] = 0; log_outcomes(f, k, off, o); cover += list(range(off, off + k))
            ns = int((o[off:off + k] == 0).sum()); sw.append((ns, nav_time(f)))
        assert sorted(cover) == list(range(N)), s  # each case exactly once
        t = sum(n * x for n, x in sw) / sum(n for n, _ in sw)  # success-weighted, from 2-decimal shard TEST lines
        comb = re.search(r'S/C/T=(\d+)/(\d+)/(\d+)', open(AR + 'native-s%d.test.log' % s).read()).groups()
        assert cnt(o) == tuple(map(int, comb)) and abs(round(t, 2) - nav_time(AR + 'native-s%d.test.log' % s)) < 1e-9, s
        src = '%d shards, weighted %.4f; 2-decimal like the s42/s47 TEST lines' % (len(sw), t)
        t = round(t, 2)
    else:
        f = AR + 'native-s%d.test.log' % s
        assert len(re.findall(r'^i/k: \d+/500', open(f).read(), re.M)) == N
        o, t, src = log_outcomes(f), nav_time(f), 'single log, case list'
    ac.append(cnt(o)); at.append(t)
    print('  AEMCARL s%d: %d/%d/%d time %.2f (%s)' % (s, *cnt(o), t, src))
row('AEMCARL (final)', ac, at, ('92.84±3.13', '2.40±1.17', '4.76±3.14', '16.90±0.50'))

# ST2: only s49/s50 raw files exist on this machine (4090 mirror). s42/47/48 values below are from vivgen/BRIEF.md, not raw data.
ST = D4 + 'st2m/st2-main/baselines/st2-main/runs/'
BRIEF_ONLY = {'final': {42: (102, 12, 386, None), 47: (400, 52, 48, 17.30), 48: (395, 31, 74, 18.51)},
              'valbest': {42: (392, 60, 48, 18.15), 47: (394, 74, 32, 16.88), 48: (413, 58, 29, 17.44)}}
EXPST = {'final': ('66.00±26.56', '8.60±4.22', '25.40±29.78', '17.90±0.84'), 'valbest': ('79.88±4.16', '11.28±2.42', '8.84±4.62', '17.57±0.72')}
for kind, d in (('final', 's%d'), ('valbest', 'valbest-s%d')):
    loc = {}
    for s in (49, 50):
        assert open(ST + (d % s) + '/test.exit').read().strip() == '0'
        o, t = json_run(ST + (d % s) + '/test500.json')
        loc[s] = cnt(o) + (t,)
        print('  ST2 %-7s s%d (raw, local): %d/%d/%d time %.2f' % (kind, s, *loc[s]))
    # s42/47/48 raw copied read-only from the school machine into st2-raw/
    for s in (42, 47, 48):
        o, t = json_run('/path/to/work/viv-ledger/st2-raw/' + (d % s) + '.json')
        loc[s] = cnt(o) + (t,)
        assert loc[s][:3] == BRIEF_ONLY[kind][s][:3], (kind, s, loc[s], BRIEF_ONLY[kind][s])
        print('  ST2 %-7s s%d (raw, school copy): %d/%d/%d time %.2f' % (kind, s, *loc[s]))
    BRIEF_ONLY[kind] = {}
    allc = [BRIEF_ONLY[kind][s][:3] if s in BRIEF_ONLY[kind] else loc[s][:3] for s in SEEDS]
    c = np.array(allc, float) / N * 100
    rates = (ms(c[:, 0]), ms(c[:, 1]), ms(c[:, 2]))
    assert rates == EXPST[kind][:3], (kind, rates)
    tt = [BRIEF_ONLY[kind][s][3] if s in BRIEF_ONLY[kind] else loc[s][3] for s in SEEDS]
    if None in tt:
        known = [x for x in tt if x is not None]
        imp = 5 * float(EXPST[kind][3].split('±')[0]) - sum(known)
        print('  ST2 %-7s 5-seed S/C/T %s / %s / %s (5/5 raw) = draft; time 17.90 needs s42 final time, absent from all local files '
              '(implied ~%.2f s from the draft mean)' % (kind, *rates, imp))
    else:
        tm = ms(tt)
        print('  ST2 %-7s 5-seed %s / %s / %s / %s (5/5 raw) %s draft' % (kind, *rates, tm, '=' if tm == EXPST[kind][3] else '!='))
        assert tm == EXPST[kind][3]

print('\nALL ASSERTIONS PASSED')
