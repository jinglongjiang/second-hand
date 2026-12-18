# Number audit for the VIV JAS letter: every number in the old and new manuscript bodies must trace to a source file.
# Read-only on all inputs. Usage: python3 check_numbers.py  (prints a markdown table; exits 1 on any failure)
import re, sys
T = '/path/to/work/'; R = T + 'repro2/'
F = open(T + 'viv-ledger/five_seed.out').read()          # main stats, Table I/II rows, failures
M = open(R + 'bid-next/mech/report.md').read()           # intervention rollouts, value probe
N = open(T + 'viv_jas_letter/figsrc/fig_numbers.txt').read()  # recomputed by fig_results.py from raw logs
NP = open(T + 'viv_jas_letter/figsrc/fig_progress_numbers.txt').read()  # recomputed by fig_progress.py from mech/runs/*.pkl and mech/vp/*.npz
CF = {k: open(R + 'bidrun/runs/viv-s42/' + k).read() for k in ('train-full.config', 'policy-viv.config', 'r1dyn-h20.config')}
AG = open(R + 'bidrun/viv/crowd_sim/envs/utils/agent.py').read()
SA = open(R + 'bidrun/viv/crowd_nav/policy/sarl.py').read()

def g(txt, pat, i=1, fl=re.M):
    m = re.search(pat, txt, fl); assert m, pat; return float(m.group(i))
row = lambda txt, pat, n: [g(txt, pat, i) for i in range(1, n + 1)]
P = {}  # label -> (raw value, source)
def add(lbl, v, src): P[lbl] = (v, src)
fs, ms, ns = 'five_seed.out', 'mech/report.md', 'figsrc/fig_numbers.txt'
pm = r'([\d.]+)±([\d.]+)'
sarl = row(F, r'^SARL success ' + pm + r' % \| collision ' + pm + r' % \| timeout ' + pm + r' % \| time ' + pm, 8)
viv = row(F, r'^VIV  success ' + pm + r' % \| collision ' + pm + r' % \| timeout ' + pm + r' % \| time ' + pm, 8)
for k, v in zip(('S', 'Ssd', 'C', 'Csd', 'T', 'Tsd', 'time', 'timesd'), zip(sarl, viv)):
    add('SARL.' + k, v[0], fs + ' §2'); add('VIV.' + k, v[1], fs + ' §2')
d = row(F, r'success \(pp\)\s+per-seed.*?mean \+([\d.]+) pp, seed-bootstrap 95% CI \[\+([\d.]+), \+([\d.]+)\].*?paired t=[\d.]+ p=([\d.]+)', 4)
for k, v in zip(('gain', 'ciLo', 'ciHi', 'p'), d): add('main.' + k, v, fs + ' §2')
for k, v in zip(('caseLo', 'caseHi'), row(F, r'success   VIV-SARL \+[\d.]+ pp, 95% CI \[\+([\d.]+), \+([\d.]+)\]', 2)): add('main.' + k, v, fs + ' §2')
add('worstVIV', g(F, r'Worst VIV seed ([\d.]+) %'), fs + ' §2'); add('bestSARL', g(F, r'best SARL seed ([\d.]+) %'), fs + ' §2')
add('pooled', g(F, r'VIV \d+/\d+/\d+ \(of (\d+)\)'), fs + ' §2')
TAB1 = {}
for key, lab in (('SARL native', 'SARL'), ('SARL v=0', 'zero'), ('SARL v=fwd', 'forward'), ('SARL v=rand', 'random'), ('VIV native', 'VIV')):
    TAB1[lab] = row(F, r'\| ' + re.escape(key) + r'\s*\| ' + r' \| '.join([pm] * 5), 10)
    for k, v in zip(('S', 'Ssd', 'C', 'Csd', 'T', 'Tsd', 'away', 'awaysd', 'rev', 'revsd'), TAB1[lab]): add('mech.%s.%s' % (lab, k), v, fs + ' §3')
# 2-decimal summaries double-round (e.g. SD 1.6529 -> "1.65" -> 1.6); recompute Table I from report.md per-seed values (S/C/T exact counts/500)
import statistics as st
for lab, key in (('SARL', 'base-native'), ('zero', 'base-zero'), ('forward', 'base-fwd'), ('random', 'base-rand'), ('VIV', 'viv-native')):
    segs = re.findall(r's\d+ ([\d.]+)/([\d.]+)/([\d.]+) ([\d.]+) ([\d.]+) ', re.search(r'^' + key + r': (.*)$', M, re.M).group(1))
    assert len(segs) == 5
    cols = [[float(x[i]) * (100 if i < 4 else 1) for x in segs] for i in range(5)]
    exact = [f(c) for c in cols for f in (st.mean, st.stdev)]
    assert all(abs(x - y) < (0.006 if i < 6 else 0.03) for i, (x, y) in enumerate(zip(exact, TAB1[lab]))), (lab, exact, TAB1[lab])  # away/rev per-seed are printed rounded
    exact[6:9] = TAB1[lab][6:9]  # away mean/SD and rev mean from five_seed.out (computed before rounding); rev SD from per-seed values
    TAB1[lab] = exact
    for k, v in zip(('S', 'Ssd', 'C', 'Csd', 'T', 'Tsd', 'away', 'awaysd', 'rev', 'revsd'), exact): add('mech.%s.%s' % (lab, k), v, ms + ' per-seed (cross-checked with ' + fs + ' §3)')
for meth in ('SARL', 'VIV'):
    cnt = [[int(x) for x in m] for m in re.findall(r'^' + meth + r'\s+s\d+\s+S/C/T (\d+)/(\d+)/(\d+)', F, re.M)]; assert len(cnt) == 5
    for j, k in enumerate(('S', 'C', 'T')):
        col = [c[j] / 5 for c in cnt]; P[meth + '.' + k] = (st.mean(col), fs + ' §1 counts'); P[meth + '.' + k + 'sd'] = (st.stdev(col), fs + ' §1 counts')
        (sarl if meth == 'SARL' else viv)[2 * j:2 * j + 2] = [st.mean(col), st.stdev(col)]
for lab, key in (('zero_vs_native', 'success SARL v=0 minus native'), ('viv_vs_zero', 'success VIV minus SARL v=0')):
    add(lab + '.gain', g(F, re.escape(key) + r'\s+per-seed.*?mean \+([\d.]+) pp'), fs + ' §3')
    add(lab + '.p', g(F, re.escape(key) + r'\s+per-seed.*?paired t=[\d.]+ p=([\d.]+)'), fs + ' §3')
for lab, key in (('zero', 'zero '), ('VIV', 'VIV ')):
    seeds = [float(x) for x in re.search(r'^' + key + r'.*per seed S: ([\d. ]+)$', N, re.M).group(1).split()]
    add('perseed.%s.min' % lab, min(seeds), ns)
TAB2 = {'SARL': sarl, 'VIV': viv}
for lab, key in (('ST2', r'ST2 final   5-seed'), ('ST2val', r'ST2 valbest 5-seed'), ('CNPP', r'CrowdNav\+\+ \(valbest\)'), ('AEMCARL', r'AEMCARL \(final\)')):
    TAB2[lab] = row(F, key + r'\s+' + r' / '.join([pm] * 4), 8)
for st, key in (('h10', '10 h.'), ('vis', '20 h. vis.')):
    for meth in ('SARL', 'VIV'):
        v = row(N, r'^' + re.escape(key) + r'\s+' + meth + r'\s+S ([\d.]+)\+-[\d.]+\s+C ([\d.]+)\+-[\d.]+\s+T ([\d.]+)', 3)
        for k, x in zip('SCT', v): add('%s.%s.%s' % (st, meth, k), x, ns + ' (test logs)')
for meth in ('SARL', 'VIV'): add('val0.' + meth, g(N, r'^' + meth + r' 0: ([\d.]+)/'), ns + ' (output.log VAL)')
vl = re.search(r'^SARL 0:.*$', N, re.M).group(0)
assert '9000:' in vl and '10000:' not in vl; add('lastVal', 9000, ns + ': last VAL episode 9000, no 10000 record')
c = row(F, r'collisions (\d+) \(a\* (\d+) / b1 (\d+) / b2 (\d+)\), timeouts (\d+), total (\d+)', 6)
for k, v in zip(('coll', 'astar', 'b1', 'b2', 'tout', 'total'), c): add('fail.' + k, v, fs + ' §4')
add('fail.rate', 100 * c[5] / P['pooled'][0], fs + ' §4 (51/2500)')
add('probe.states', g(M, r'value probe: (\d+) pooled'), ms + ':42'); add('probe.uncrowded', g(M, r'\(n=(\d+)\)'), ms + ':42')
add('probe.gap', g(M, r'nearest human gap > ([\d.]+) m'), ms + ':42'); add('probe.perModel', g(M, r'\((\d+) per model'), ms + ':42')
U = M[M.index('uncrowded states'):]; A = M[M.index('all states'):M.index('uncrowded states')]
sh = r'^\| (base|viv) \| ' + r' \| '.join([r'[\d.]+ ± [\d.]+'] * 3) + r' \| ([\d.]+) ± [\d.]+ \| ([\d.]+) ± [\d.]+ \| ([\d.]+) ± [\d.]+'
add('probe.share.unc', 100 * g(U, sh, 2), ms + ' uncrowded share'); add('probe.share.all', 100 * g(A, sh, 2), ms + ' all-state share')
ub = re.findall(sh, U, re.M); add('back.SARL', 100 * float(ub[0][2]), ms + ' uncrowded back'); add('back.zero', 100 * float(ub[0][3]), ms + ' uncrowded backz')
add('back.VIV', 100 * float(ub[1][2]), ms + ' uncrowded back (viv)'); add('back.p', g(U, r'base back native vs vel=0 \(same net\): paired p=([\d.]+)'), ms)
add('share.VIV', 100 * float(ub[1][1]), ms + ' uncrowded share (viv)')
add('spearman.rho', g(M, r'rho=([\d.]+)'), ms + ':63'); add('spearman.p', g(M, r'rho=[\d.]+ p=([\d.]+)'), ms + ':63'); add('spearman.n', g(M, r'over (\d+) models'), ms + ':63')
cfg = lambda f, k: g(CF[f], r'^' + k + r'\s*=\s*([\d.]+)')
for k, f in (('il_episodes', 'train-full.config'), ('train_episodes', 'train-full.config'), ('rl_learning_rate', 'train-full.config'),
             ('epsilon_start', 'train-full.config'), ('epsilon_end', 'train-full.config'), ('epsilon_decay', 'train-full.config'),
             ('target_update_interval', 'train-full.config'), ('evaluation_interval', 'train-full.config'), ('gamma', 'policy-viv.config'),
             ('speed_samples', 'policy-viv.config'), ('rotation_samples', 'policy-viv.config'), ('circle_radius', 'r1dyn-h20.config'),
             ('time_step', 'r1dyn-h20.config'), ('time_limit', 'r1dyn-h20.config'), ('human_num', 'r1dyn-h20.config'), ('test_size', 'r1dyn-h20.config')):
    add('cfg.' + k, cfg(f, k), 'runs/viv-s42/' + f)
add('cfg.actions', P['cfg.speed_samples'][0] * P['cfg.rotation_samples'][0] + 1, 'policy-viv.config: 5*16+1')
add('vpref.lo', g(AG, r'uniform\(([\d.]+), ([\d.]+)\)', 1), 'viv/.../utils/agent.py:44'); add('vpref.hi', g(AG, r'uniform\(([\d.]+), ([\d.]+)\)', 2), 'viv/.../utils/agent.py:44')
assert 'drop robot\'s own (vx, vy)' in SA and 'input_dim != 13' in open(R + 'bidrun/hold/crowd_nav/policy/sarl.py').read()
add('dim.full', 6 + 7, 'len(s^r)+len(s^h)=6+7; hold/sarl.py input_dim 13'); add('dim.viv', 6 + 7 - 2, 'viv/sarl.py drop_self_vel removes 2')
add('humans10', 10, fs + ' §5 "10 humans"'); add('CI', 95, 'confidence level')
for s in (42, 47, 48, 49, 50): add('seed%d' % s, s, fs + ' §1 seed list')
add('nSARLmodels', 5, ms + ' spearman: 5 SARL + 5 VIV')
nps = 'figsrc/fig_progress_numbers.txt'
for lab, key in (('SARL', 'SARL'), ('zero', 'SARL, \\$v\\{=\\}0\\$'), ('VIV', 'VIV')):
    add('prog15.' + lab, g(NP, r'^' + key + r' arrived@10s [\d.]+ @15s ([\d.]+)'), nps + ' Fig.3a')
    bins = [float(x) for x in re.search(r'^' + key + r' arrived.*away by dist bin (.*)$', NP, re.M).group(1).split()]
    add('bin.%s.lo' % lab, min(bins[2:7]), nps + ' Fig.3b bins 2-7 m'); add('bin.%s.hi' % lab, max(bins[2:7]), nps + ' Fig.3b bins 2-7 m')
add('mech.changed', g(NP, r'argmax changed ([\d.]+)'), nps + ' MECH'); add('mech.ratio', g(NP, r'top-2 gap ([\d.]+)'), nps + ' MECH')
TAB3 = {lab: [float(x) for x in re.findall(r'\$([\d.]+)\\pm([\d.]+)\$', re.search(r'^' + key + r' & (.*)$', NP, re.M).group(1)) for x in x]
        for lab, key in (('SARL', 'SARL'), ('zero', 'SARL, \\$v\\{=\\}0\\$'), ('VIV', 'VIV'))}
for lab in TAB3: assert len(TAB3[lab]) == 8
for lab, i, rep in (('SARL', 4, 'back.SARL'), ('zero', 4, 'back.zero'), ('VIV', 4, 'back.VIV')): assert '%.1f' % TAB3[lab][i] == '%.1f' % P[rep][0], lab  # probe re-run matches report.md
add('pair.SARL', TAB3['SARL'][6], nps + ' TABLE3'); add('pair.zero', TAB3['zero'][6], nps + ' TABLE3'); add('pair.VIV', TAB3['VIV'][6], nps + ' TABLE3')
add('t15', 15, 'Fig.3a time mark (s)'); add('bin.from', 2, 'Fig.3b range start (m)'); add('bin.to', 7, 'Fig.3b range end (m)')
STRUCT = {'0': 'velocity set to 0 / RL episode 0 / (v_pref,0) / axis start', '1': 'subscript s^h_1', '2': 'ST^2 method name; Fig.3b range start 2 m'}

# prose map: displayed string -> labels it stands for (all must round to it)
MAP = {'78.2': ['SARL.S'], '98.0': ['VIV.S', 'h10.SARL.S'], '95.6': ['mech.zero.S'], '93.8': ['mech.forward.S'], '94.9': ['mech.random.S'],
 '17.9': ['SARL.T'], '2.1': ['mech.zero.T'], '23.1': ['mech.SARL.away'], '14.3': ['mech.zero.away'], '16.3': ['mech.random.away'], '6.6': ['mech.SARL.rev'], '2.3': ['mech.zero.rev'],
 '17.4': ['zero_vs_native.gain'], '0.003': ['zero_vs_native.p', 'main.p'], '2.4': ['viv_vs_zero.gain'], '0.06': ['viv_vs_zero.p'],
 '2.0': ['mech.zero.Ssd', 'fail.rate'], '0.3': ['VIV.Ssd'], '93.0': ['perseed.zero.min'], '97.6': ['perseed.VIV.min', 'worstVIV'],
 '19.8': ['main.gain'], '14.4': ['main.ciLo'], '25.8': ['main.ciHi'], '17.7': ['main.caseLo'], '22.0': ['main.caseHi'],
 '3.9': ['SARL.C'], '1.4': ['VIV.C'], '0.6': ['VIV.T', 'h10.VIV.C'], '86.2': ['bestSARL'], '14.5': ['VIV.time'], '17.2': ['SARL.time'],
 '85.6': ['val0.VIV'], '46.2': ['val0.SARL'], '99.3': ['h10.VIV.S'], '1.6': ['h10.SARL.C'], '96': ['vis.VIV.S', 'vis.SARL.S'],
 '95.9': ['vis.SARL.S'], '96.1': ['vis.VIV.S'], '3.2': ['vis.SARL.C'], '1.7': ['vis.VIV.C'], '1.0': ['vis.SARL.T'], '2.2': ['vis.VIV.T'],
 '51': ['fail.total'], '2500': ['pooled'], '35': ['fail.coll'], '7': ['fail.astar', 'bin.to'], '20': ['fail.b1', 'cfg.human_num'], '8': ['fail.b2'],
 '16': ['fail.tout', 'cfg.rotation_samples'], '3000': ['probe.states', 'cfg.il_episodes'], '940': ['probe.uncrowded'], '81': ['cfg.actions'],
 '60.5': ['probe.share.unc'], '56.7': ['probe.share.all'], '18.9': ['back.SARL'], '9.6': ['back.zero'], '9.4': ['back.VIV'], '0.0011': ['back.p'],
 '0.929': ['spearman.rho'], '0.0001': ['spearman.p'], '10': ['humans10', 'spearman.n'], '5': ['cfg.speed_samples', 'nSARLmodels'],
 '0.9': ['cfg.gamma'], '10000': ['cfg.train_episodes'], '0.001': ['cfg.rl_learning_rate'], '0.5': ['cfg.epsilon_start', 'vpref.lo'],
 '0.1': ['cfg.epsilon_end'], '4000': ['cfg.epsilon_decay'], '50': ['cfg.target_update_interval', 'seed50'], '4': ['cfg.circle_radius'],
 '0.25': ['cfg.time_step'], '1.8': ['vpref.hi'], '25': ['cfg.time_limit'], '500': ['cfg.test_size'], '13': ['dim.full'], '11': ['dim.viv'],
 '9000': ['lastVal'], '1000': ['cfg.evaluation_interval'], '95': ['CI'], '42': ['seed42'], '47': ['seed47'], '48': ['seed48'], '49': ['seed49'],
 '1': ['probe.gap'], '25.4': ['prog15.SARL'], '47.1': ['prog15.zero'], '62.9': ['prog15.VIV'], '16.4': ['bin.SARL.lo'], '22.4': ['bin.SARL.hi'],
 '8.2': ['bin.zero.lo'], '13.4': ['bin.zero.hi'], '6.7': ['bin.VIV.lo'], '7.9': ['bin.VIV.hi'], '74.8': ['mech.changed'], '2.5': ['mech.ratio'],
 '34.0': ['pair.SARL'], '22.6': ['pair.zero'], '21.9': ['pair.VIV'], '15': ['t15']}  # '1' also appears as the subscript in s^h_1
assert P['share.VIV'][0] == 0; STRUCT['0'] += "; old '0%% for VIV' = %s viv share 0.000" % ms
def ok(disp, v):
    nd = len(disp.split('.')[1]) if '.' in disp else 0
    return ('%.*f' % (nd, v)) == disp
bad = []
for k, labs in MAP.items():
    for l in labs:
        if not ok(k, P[l][0]): bad.append('MAP %s: %s=%r' % (k, l, P[l][0]))

def body(path, start):
    s = open(path).read(); s = s[s.index(start):s.index('\\bibliographystyle')]
    s = s.replace('10\\,000', '10000').replace('10^{-3}', '0.001').replace('\\pm', ' \\pm ').replace('\\,', ' ')
    s = re.sub(r'\\(cite|label|ref|includegraphics|setlength\{\\tabcolsep\}|multicolumn)(\[[^]]*\])?\{[^}]*\}', ' ', s)
    s = re.sub(r'(\d+)k\b', r'\g<1>000', s)
    return s
NUM = re.compile(r'(?<![A-Za-z\d.])\d+(?:\.\d+)?(?![A-Za-z\d])')
def tables(s):  # positional check of every table cell against its source row
    out = []
    for line in s.splitlines():
        if '&' not in line or '\\pm' not in line: continue  # data rows only
        cells = [re.sub(r'\\mathbf\{([\d.]+)\}', r'\1', c) for c in line.split('&')]
        vals = [x for c in cells[1:] for x in NUM.findall(c)]
        name = cells[0]
        if 'Value Probe' in s[s.rfind('\\begin{table}', 0, s.index(line)):s.index(line)]:
            key = 'zero' if 'v{=}0' in name else ('VIV' if 'VIV' in name else 'SARL'); src = TAB3[key]
        elif 'Tout.' in s[:s.index(line)][-2000:] and 'Away' in s[max(0, s.rfind('\\begin{table}', 0, s.index(line))):s.index(line)]:
            key = next(k for k in ('zero', 'forward', 'random', 'VIV', 'SARL') if k in name); src = TAB1[key]
        else:
            key = next(k for k, t in (('ST2val', 'val.-selected'), ('ST2', 'ST$^2$'), ('CNPP', 'CrowdNav'), ('AEMCARL', 'AEMCARL'), ('VIV', 'VIV'), ('SARL', 'SARL')) if t in name); src = TAB2[key]
        for disp, v in zip(vals, src):
            out.append((disp, 'table:%s' % key, ok(disp, v)))
        assert len(vals) == len(src), line
    return out

def audit(tag, path, start):
    s = body(path, start); tab = tables(s); tl = [l for l in s.splitlines() if '&' in l and 'Succ.' not in l]
    prose = '\n'.join(l for l in s.splitlines() if l not in tl)
    toks = NUM.findall(prose); cnt = {}
    for t in toks: cnt[t] = cnt.get(t, 0) + 1
    rows = []
    for t in sorted(cnt, key=lambda x: (float(x), x)):
        if t in MAP: rows.append((t, cnt[t], '; '.join('%s=%.6g [%s]' % (l, P[l][0], P[l][1]) for l in MAP[t]), 'OK'))
        elif t in STRUCT: rows.append((t, cnt[t], STRUCT[t], 'structural'))
        else: rows.append((t, cnt[t], '-', 'UNSOURCED')); bad.append('%s unsourced %s' % (tag, t))
    tb = [x for x in tab if not x[2]]
    for x in tb: bad.append('%s table cell %s %s mismatch' % (tag, x[0], x[1]))
    print('\n### %s: %s\nprose numbers: %d tokens, %d distinct; table cells: %d checked, %d mismatches' % (tag, path, len(toks), len(cnt), len(tab), len(tb)))
    print('| number | count | source (label=raw [file]) | status |\n|---|---|---|---|')
    for r in rows: print('| %s | %d | %s | %s |' % r)
    return set(cnt)

old = audit('OLD', T + 'viv_jas/main.tex', '\\begin{abstract}')
new = audit('NEW', T + 'viv_jas_letter/main.tex', 'Dear Editor')
print('\nremoved from prose:', sorted(old - new, key=float)); print('added to prose:', sorted(new - old, key=float))
print('\nFAILURES:', bad if bad else 'none'); sys.exit(1 if bad else 0)
