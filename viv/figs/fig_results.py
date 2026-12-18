# Five-seed (42,47,48,49,50) versions of the VIV letter figures. Read-only on all inputs; writes only into this folder.
# Derived from /path/to/work/viv-letter-fig/fig_main.py and fig_curves_1col.py.
import re, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/path/to/work/repro2/'; OUT = '/path/to/work/viv_jas_letter/'  # copy of viv-ledger/figs/make_figs_5seed.py: Fig.2 only, success axis from 0, 'Away choice'
SEEDS = (42, 47, 48, 49, 50)
log = open(OUT + 'figsrc/fig_numbers.txt', 'w')
def say(*a): print(*a); print(*a, file=log)

# ---- test S/C/T counts (500 episodes) from the test logs behind Table 1 ----
def sct(f):
    t = open(f).read()
    nc = len(re.findall(r'Collision cases:(.*)', t)[-1].split()); nt = len(re.findall(r'Timeout cases:(.*)', t)[-1].split())
    return np.array([500 - nc - nt, nc, nt])
B20 = {42: 'at-eval/base-s42.log', 47: 'at-eval/base-s47.log', 48: 'at-eval/base-s48.log',
       49: 'bidrun/runs/base-s49.test.log', 50: 'bidrun/runs/base-s50.test.log'}
TESTS = {'20 h.': (B20, {s: 'bidrun/runs/viv-s%d.test.log' % s for s in SEEDS}),
         '10 h.': ({s: 'bidrun/runs/h10nq-s%d.test.log' % s for s in SEEDS}, {s: 'bidrun/runs/h10viv-s%d.test.log' % s for s in SEEDS}),
         '20 h. vis.': ({s: 'bidrun/runs/visnq-s%d.test.log' % s for s in SEEDS}, {s: 'bidrun/runs/visviv-s%d.test.log' % s for s in SEEDS})}
M = {}  # setting -> (2 methods, 5 seeds, 3) in percent
say('## Test S/C/T per seed (counts of 500) and mean +- SD over seeds (%)')
for k, (b, v) in TESTS.items():
    M[k] = np.stack([np.stack([sct(R + d[s]) for s in SEEDS]) for d in (b, v)]) / 5.0
    for j, (name, d) in enumerate((('SARL', b), ('VIV', v))):
        say('%-10s %-4s ' % (k, name) + '  '.join('s%d %d/%d/%d' % ((s,) + tuple((M[k][j, i] * 5).round().astype(int))) for i, s in enumerate(SEEDS)))
        mu, sd = M[k][j].mean(0), M[k][j].std(0, ddof=1)
        say('%-10s %-4s S %.2f+-%.2f  C %.2f+-%.2f  T %.2f+-%.2f   [%s]' % (k, name, mu[0], sd[0], mu[1], sd[1], mu[2], sd[2], ', '.join(d[s] for s in SEEDS)))
# self-check against Table 1 bottom rows (5-seed rates already in the letter)
assert np.allclose(M['10 h.'].mean(1), [[98.00, 1.60, 0.40], [99.28, 0.64, 0.08]])
assert np.allclose(M['20 h. vis.'].mean(1), [[95.88, 3.16, 0.96], [96.12, 1.72, 2.16]])
GRP = list(TESTS)

# ---- training logs (same files as fig_curves_1col.py) ----
P1 = 'claude/p1dyn/runs/r1dynnqg-h20-10k-s%d/output.log'  # rl_model md5 == heldout/base-s{42,47,48}
BASE = {s: R + (P1 % s if s in (42, 47, 48) else 'bidrun/runs/base-s%d/output.log' % s) for s in SEEDS}
VIV = {s: R + 'bidrun/runs/viv-s%d/output.log' % s for s in SEEDS}
GRAY, BLUE = '#7a7a7a', '#1f5fa8'
pat = lambda k: re.compile(k + r' in episode (\d+) has success rate: ([\d.]+), collision rate: ([\d.]+)')
def read(f, k):
    a = np.array([[float(x) for x in m] for m in pat(k).findall(open(f).read())])
    assert len(a) == (10 if k == 'VAL  ' else 10000), (f, k, len(a))
    return a
CUR = {g: (np.stack([read(d[s], 'VAL  ') for s in SEEDS]), np.stack([read(d[s], 'TRAIN') for s in SEEDS])) for g, d in (('SARL', BASE), ('VIV', VIV))}
say('\n## Validation (episode: mean success %, mean timeout %) over 5 seeds')
for g, (val, _) in CUR.items():
    say(g, '; '.join('%d: %.1f/%.1f' % (e, s, t) for e, s, t in zip(val[0, :, 0], val[:, :, 1].mean(0) * 100, (1 - val[:, :, 1] - val[:, :, 2]).mean(0) * 100)))
    say(g, 'files:', ', '.join((BASE if g == 'SARL' else VIV)[s] for s in SEEDS))

# ---- intervention rollouts: reuse run_metrics from analyze.py (exec only its definitions; the rest writes figures) ----
D = R + 'bid-next/mech/'
src = open(D + 'analyze.py').read(); ns = {}
exec(src[:src.index('\ngroups =')], ns)
assert tuple(ns['SEEDS']) == SEEDS
CONDS = [('base', 'native', 'SARL'), ('base', 'zero', 'zero'), ('base', 'fwd', 'fwd.'), ('base', 'rand', 'rand.'), ('viv', 'native', 'VIV')]
IV = {lab: [ns['run_metrics'](D + 'runs/%s-s%d-%s.pkl' % (g, s, c)) for s in SEEDS] for g, c, lab in CONDS}
say('\n## Test-time intervention (bid-next/mech/runs/{base,viv}-s{seed}-{cond}.pkl), %, mean +- SD over 5 seeds')
for lab, rs in IV.items():
    S, Tt = np.array([r['S'] for r in rs]) * 100, np.array([r['T'] for r in rs]) * 100
    say('%-6s S %.1f+-%.1f  T %.1f+-%.1f   per seed S: %s' % (lab, S.mean(), S.std(ddof=1), Tt.mean(), Tt.std(ddof=1), ' '.join('%.1f' % v for v in S)))

# ---- (b) fig_combined_5seed.png: one column, >= 7 pt ----
INT = '#b5651d'  # intervention colour; gray/blue kept from the letter figures
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2})
def combined(path, with_c, H, hr, hs, adj):
    fig = plt.figure(figsize=(3.45, H), dpi=600)
    gs = fig.add_gridspec(2, 6, height_ratios=hr, hspace=hs, wspace=2.2)
    xa = np.arange(3); w = 0.38
    axa = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3)]
    for i, (a, nm, top) in enumerate(zip(axa, ('Success (%)', 'Collision (%)', 'Timeout (%)'), (100, 6, 25))):
        for j, (c, lab) in enumerate(((GRAY, 'SARL'), (BLUE, 'VIV'))):
            mu = np.array([M[k][j, :, i].mean() for k in GRP]); sd = np.array([M[k][j, :, i].std(ddof=1) for k in GRP])
            a.bar(xa + (j - 0.5) * w, mu, w * 0.92, color=c, label=lab, zorder=2,
                  yerr=sd, error_kw=dict(lw=0.5, capsize=1, capthick=0.5, ecolor='#333333'))
        a.set_xticks(xa); a.set_xticklabels(('20 h.', '10 h.', 'vis.'), rotation=40, ha='right', rotation_mode='anchor')
        a.set_title(nm, fontsize=7, pad=2); a.set_ylim(0, top); a.grid(axis='y', alpha=0.25, lw=0.4, zorder=0)
        a.tick_params(pad=1)
    axa[0].text(-0.62, 1.2, '(a)', transform=axa[0].transAxes, fontweight='bold')
    fig.legend(*axa[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    # (b) validation success curves, 20 h.
    ab = fig.add_subplot(gs[1, :3] if with_c else gs[1, :])
    for g, c in (('SARL', GRAY), ('VIV', BLUE)):
        val = CUR[g][0]; ep = val[0, :, 0]
        for r in val[:, :, 1]: ab.plot(ep, r * 100, c=c, lw=0.4, alpha=0.45)
        ab.plot(ep, val[:, :, 1].mean(0) * 100, c=c, lw=1.3, marker='o', ms=1.8)
    ab.set_ylim(0, 100); ab.set_ylabel('Val. success (%)' if with_c else 'Val. success\n(%)', labelpad=1); ab.set_xlabel('RL episode', labelpad=1); ab.grid(alpha=0.25, lw=0.4)
    ab.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%gk' % (v / 1000))); ab.set_xticks((0, 3000, 6000, 9000)); ab.set_xlim(0, ep[-1]); ab.tick_params(pad=1)
    if with_c: ab.text(-0.30, 1.06, '(b)', transform=ab.transAxes, fontweight='bold')
    else: fig.text(0.01, ab.get_position().y1 + 0.02, '(b)', fontweight='bold')
    if with_c:  # Greedy action on the shared uncrowded probe states.
        ac = fig.add_subplot(gs[1, 3:])
        vals = []
        for g, zero in [('base', False), ('base', True), ('viv', False)]:
            v = []
            for seed in SEEDS:
                d = np.load(D + 'vp/%s-s%d.npz' % (g, seed))
                mask = d['dmin'] > 1.0
                q = d['q_zero' if zero else 'q']; progress = d['progress']
                assert mask.sum() == 940 and q.shape[1] == 81
                v.append(100 * (progress[np.arange(len(q)), q.argmax(axis=1)][mask] < 0).mean())
            vals.append(v)
        assert np.allclose(np.mean(vals, axis=1), [18.87234, 9.63830, 9.42553], atol=0.001)
        for i, (v, c) in enumerate(zip(vals, [GRAY, INT, BLUE])):
            ac.bar(i, np.mean(v), 0.65, color=c, zorder=2)
            ac.scatter(i + np.linspace(-0.18, 0.18, len(v)), v, s=4, c='#222222', zorder=3, lw=0)
            ac.text(i, max(v) + 1.2, '%.1f' % np.mean(v), ha='center', fontsize=6)  # above the dots so they never overlap
        ac.set_xticks(range(3)); ac.set_xticklabels(['SARL', 'SARL\nzero', 'VIV'])
        ac.set_ylim(0, 27); ac.set_ylabel('Away choice (%)', labelpad=1)
        ac.grid(axis='y', alpha=0.25, lw=0.4, zorder=0); ac.tick_params(pad=1)
        ac.text(-0.38, 1.06, '(c)', transform=ac.transAxes, fontweight='bold')
    fig.subplots_adjust(**adj)
    fig.savefig(OUT + path); plt.close(fig)

combined('fig_results.png', True, 3.3, (1, 1.05), 0.6, dict(left=0.14, right=0.99, top=0.86, bottom=0.12))
log.close(); print('ok')
