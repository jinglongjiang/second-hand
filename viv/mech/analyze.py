# Aggregate rollouts (runs/*.pkl) and value probes (vp/*.npz) -> tables (stdout) + fig_behavior.png + fig_value.png
import pickle, glob, os, numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = '/path/to/work/repro2/bid-next/mech/'
SEEDS = [42, 47, 48, 49, 50]

def ep_metrics(e):
    p, g = e['pos'], np.array(e['goal'])
    d = np.hypot(*(p - g).T)
    away = np.diff(d) > 1e-6
    a = e['act']; mv = np.hypot(*a.T) > 0.05
    a2 = a[mv]
    rev = int(np.sum(np.sum(a2[1:] * a2[:-1], 1) < 0)) if len(a2) > 1 else 0  # turns of more than 90 degrees
    return away.sum(), len(away), rev, d[-1]

def run_metrics(f):
    eps = pickle.load(open(f, 'rb'))['eps']; n = len(eps)
    m = [ep_metrics(e) for e in eps]
    tout = [x[3] for x, e in zip(m, eps) if e['res'] == 'T']
    return dict(S=sum(e['res'] == 'S' for e in eps) / n, C=sum(e['res'] == 'C' for e in eps) / n,
                T=sum(e['res'] == 'T' for e in eps) / n, n=n,
                away=sum(x[0] for x in m) / sum(x[1] for x in m), rev=np.mean([x[2] for x in m]),
                tdist=np.median(tout) if tout else np.nan, ntout=len(tout),
                time_S=np.mean([e['time'] for e in eps if e['res'] == 'S']))

groups = [('base', c) for c in ['native', 'zero', 'fwd', 'rand']] + [('viv', 'native')]
R = {}
for g, c in groups:
    R[(g, c)] = [run_metrics(D + 'runs/%s-s%d-%s.pkl' % (g, s, c)) for s in SEEDS]

def col(g, c, k): return np.array([r[k] for r in R[(g, c)]])
def ms(x): return '%.3f ± %.3f' % (np.nanmean(x), np.nanstd(x, ddof=1))

print('## rollouts: test cases 0-499, 5 seeds each (mean ± sd over seeds)')
keys = ['S', 'C', 'T', 'away', 'rev', 'tdist', 'time_S']
print('| group | ' + ' | '.join(keys) + ' |'); print('|' + '---|' * (len(keys) + 1))
for g, c in groups:
    print('| %s-%s | ' % (g, c) + ' | '.join(ms(col(g, c, k)) for k in keys) + ' |')
print('\nper seed (S/C/T, away, rev, tdist[n timeouts]):')
for g, c in groups:
    print('%s-%s: ' % (g, c) + '; '.join('s%d %.3f/%.3f/%.3f %.3f %.2f %.2f[%d]' % (s, r['S'], r['C'], r['T'], r['away'], r['rev'], r['tdist'], r['ntout'])
                                       for s, r in zip(SEEDS, R[(g, c)])))
print('\n## tests')
for c in ['zero', 'fwd', 'rand']:
    for k in ['S', 'T', 'away', 'rev']:
        a, b = col('base', 'native', k), col('base', c, k)
        print('paired base-native vs base-%s %s: diff %+.3f, t-test p=%.4f, seeds improved %d/5' % (
            c, k, (b - a).mean(), stats.ttest_rel(a, b).pvalue, np.sum((b > a) if k == 'S' else (b < a))))
for k in ['S', 'T', 'away', 'rev', 'tdist']:
    a, b = col('base', 'native', k), col('viv', 'native', k)
    print('base vs viv %s: Welch p=%.4f, Mann-Whitney p=%.4f' % (k, stats.ttest_ind(a, b, equal_var=False).pvalue,
                                                           stats.mannwhitneyu(a, b, alternative='two-sided').pvalue))
for k in ['S', 'T', 'away', 'rev']:
    a, b = col('base', 'zero', k), col('viv', 'native', k)
    print('base-zero vs viv %s: Welch p=%.4f' % (k, stats.ttest_ind(a, b, equal_var=False).pvalue))

# ---------- value probes ----------
V = {}
for g in ['base', 'viv']:
    for s in SEEDS:
        d = np.load(D + 'vp/%s-s%d.npz' % (g, s)); V[(g, s)] = d
def vm(d, uncrowded_only=False):
    q, qz, pr = d['q'], d['q_zero'], d['progress']
    sel = d['dmin'] > 1.0 if uncrowded_only else np.ones(len(q), bool)
    q, qz, pr = q[sel], qz[sel], pr[sel]
    i = np.arange(len(q))
    back = (pr[i, q.argmax(1)] < 0).mean(); backz = (pr[i, qz.argmax(1)] < 0).mean()
    # pairwise: among (backward, forward) action pairs, share where the backward one has the higher Q
    pw = []
    for qq, pp in zip(q, pr):
        b, f = qq[pp < -1e-6], qq[pp > 1e-6]
        pw.append((b[:, None] > f[None, :]).mean())
    gn = np.hypot(*d['grad'].T)
    return dict(n=sel.sum(), back=back, backz=backz, pair=np.mean(pw), grad=np.mean(gn[sel]),
                dvel=np.mean(d['v_dvel'][sel]), share=np.mean(d['v_dvel'][sel] / d['v_spread'][sel]),
                cur_dv=np.mean(np.abs(d['v_cur'] - d['v_cur_zero'])[sel]))
VM = {(g, s, u): vm(V[(g, s)], u) for g in ['base', 'viv'] for s in SEEDS for u in [False, True]}
print('\n## value probe: %d pooled states (300 per model from native rollouts of cases 0-99, every 4th step); uncrowded = nearest human gap > 1.0 m (n=%d)'
      % (len(V[('base', 42)]['q']), VM[('base', 42, True)]['n']))
vk = ['grad', 'cur_dv', 'dvel', 'share', 'back', 'backz', 'pair']
for u in [False, True]:
    print('\n%s states' % ('uncrowded' if u else 'all'))
    print('| group | ' + ' | '.join(vk) + ' |'); print('|' + '---|' * (len(vk) + 1))
    for g in ['base', 'viv']:
        print('| %s | ' % g + ' | '.join(ms([VM[(g, s, u)][k] for s in SEEDS]) for k in vk) + ' |')
    for k in ['back', 'pair', 'grad']:
        a = [VM[('base', s, u)][k] for s in SEEDS]; b = [VM[('viv', s, u)][k] for s in SEEDS]
        print('base vs viv %s: Welch p=%.4f MW p=%.4f' % (k, stats.ttest_ind(a, b, equal_var=False).pvalue,
                                                         stats.mannwhitneyu(a, b, alternative='two-sided').pvalue))
    a = [VM[('base', s, u)]['back'] for s in SEEDS]; b = [VM[('base', s, u)]['backz'] for s in SEEDS]
    print('base back native vs vel=0 (same net): paired p=%.4f' % stats.ttest_rel(a, b).pvalue)
# link: per-model value-level backward preference vs rollout behaviour (10 models)
xb = [VM[(g, s, True)]['back'] for g in ['base', 'viv'] for s in SEEDS]
yt = [r['T'] for g in ['base', 'viv'] for r in R[(g, 'native')]]
print('spearman(back@uncrowded, timeout rate) over 10 models: rho=%.3f p=%.4f' % stats.spearmanr(xb, yt))

# ---------- figures ----------
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#555',
                     'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444', 'font.family': 'DejaVu Sans'})
BLUE, LBLUE, ORANGE = '#2a78d6', '#86b6ef', '#eb6834'
labels = ['SARL', 'SARL\nv=0', 'SARL\nv=fwd', 'SARL\nv=rand', 'VIV']
colors = [BLUE, LBLUE, LBLUE, LBLUE, ORANGE]
def strip(ax, vals, ylabel, title):
    rng = np.random.RandomState(1)
    for i, (v, c) in enumerate(zip(vals, colors)):
        v = np.asarray(v, float)
        ax.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=22, color=c, edgecolor='white', linewidth=0.6, zorder=3)
        ax.hlines(np.nanmean(v), i - .28, i + .28, color='#222', lw=1.5, zorder=4)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels[:len(vals)], fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title, loc='left', fontsize=9.5, fontweight='bold')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
strip(axs[0], [col(g, c, 'T') * 100 for g, c in groups], 'Timeout rate (%)', '(a) Timeouts')
strip(axs[1], [col(g, c, 'S') * 100 for g, c in groups], 'Success rate (%)', '(b) Success')
strip(axs[2], [col(g, c, 'away') * 100 for g, c in groups], 'Steps moving away from goal (%)', '(c) Away-from-goal steps')
strip(axs[3], [col(g, c, 'rev') for g, c in groups], 'Reversals (>90°) per episode', '(d) Direction reversals')
fig.text(0.5, -0.02, 'Test cases 0–499, 5 seeds per model (dots), bar = seed mean. "v=0/fwd/rand": parent SARL with its robot-velocity '
         'input overwritten at test time only (no retraining).', ha='center', fontsize=7.5, color='#444')
fig.tight_layout(); fig.savefig(D + 'fig_behavior.png', dpi=300, bbox_inches='tight'); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.9))
def strip2(ax, vals, labs, cols, ylabel, title):
    rng = np.random.RandomState(2)
    for i, (v, c) in enumerate(zip(vals, cols)):
        ax.scatter(i + rng.uniform(-.1, .1, len(v)), v, s=22, color=c, edgecolor='white', linewidth=0.6, zorder=3)
        ax.hlines(np.mean(v), i - .25, i + .25, color='#222', lw=1.5, zorder=4)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=8); ax.set_xlim(-.6, len(vals) - .4)
    ax.set_ylabel(ylabel); ax.set_title(title, loc='left', fontsize=9.5, fontweight='bold')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
g_ = lambda g, k, u=True: [VM[(g, s, u)][k] for s in SEEDS]
strip2(axs[0], [np.array(g_('base', 'share', False)) * 100, np.array(g_('viv', 'share', False)) * 100], ['SARL', 'VIV'], [BLUE, ORANGE],
       '|V(s\'; v) − V(s\'; 0)| / std_a V(s\') (%)', '(a) Velocity effect on V')
strip2(axs[1], [np.array(g_('base', 'back')) * 100, np.array(g_('base', 'backz')) * 100, np.array(g_('viv', 'back')) * 100],
       ['SARL', 'SARL\nv=0', 'VIV'], [BLUE, LBLUE, ORANGE], 'States where best action\nmoves away from goal (%)', '(b) Greedy choice backs off')
strip2(axs[2], [np.array(g_('base', 'pair')) * 100, np.array(g_('viv', 'pair')) * 100], ['SARL', 'VIV'], [BLUE, ORANGE],
       'Backward ranked above\nforward action (% of pairs)', '(c) Action ranking')
fig.text(0.5, -0.02, 'Same pooled states for all models (3000 states from native rollouts). (b),(c): uncrowded states only '
         '(nearest-human gap > 1 m). 5 seeds per model.', ha='center', fontsize=7.5, color='#444')
fig.tight_layout(); fig.savefig(D + 'fig_value.png', dpi=300, bbox_inches='tight'); plt.close(fig)
print('figs written')
