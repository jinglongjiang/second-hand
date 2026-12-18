# Fig. 3 and Table III numbers, recomputed from existing test rollouts and value-probe files (read-only; no new runs).
# (a) share of episodes that reached the goal by time t; (b) share of away steps by distance to goal.
# Also writes the value-probe table rows (Table III) computed from mech/vp/*.npz.
import pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M = '/path/to/work/repro2/bid-next/mech/'; OUT = '/path/to/work/viv_jas_letter/'; SEEDS = (42, 47, 48, 49, 50)
G = [('SARL', 'base', 'native', '#2a78d6', '-'), ('SARL, $v{=}0$', 'base', 'zero', '#86b6ef', '--'), ('VIV', 'viv', 'native', '#eb6834', '-')]
T = np.arange(0, 25.01, 0.25); B = np.arange(0, 8.01, 1.0); log = []
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix'})
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75), dpi=600)
for nm, g, c, col, ls in G:
    arr, aw = [], []
    for s in SEEDS:
        d = pickle.load(open(M + 'runs/%s-s%d-%s.pkl' % (g, s, c), 'rb')); assert len(d['eps']) == 500
        t = np.array([e['time'] for e in d['eps'] if e['res'] == 'S'])
        arr.append([(t <= x + 1e-9).sum() / 500 * 100 for x in T])
        num, den = np.zeros(len(B) - 1), np.zeros(len(B) - 1)
        for e in d['eps']:
            dist = np.hypot(*(e['pos'] - np.array(e['goal'])).T); away = np.diff(dist) > 1e-6  # same away test as analyze.py
            k = np.clip(np.digitize(dist[:-1], B) - 1, 0, len(B) - 2); np.add.at(num, k, away); np.add.at(den, k, 1)
        aw.append(num / np.maximum(den, 1) * 100)
    arr, aw = np.mean(arr, 0), np.mean(aw, 0)
    ax[0].plot(T, arr, color=col, ls=ls, lw=1.0, label=nm); ax[1].plot((B[:-1] + B[1:]) / 2, aw, color=col, ls=ls, lw=1.0, marker='o', ms=2)
    log.append('%s arrived@10s %.1f @15s %.1f @25s %.1f | away by dist bin %s' % (nm, arr[40], arr[60], arr[-1], ' '.join('%.1f' % x for x in aw)))
ax[0].set_xlabel('Time (s)'); ax[0].set_ylabel('Reached goal (%)'); ax[0].set_ylim(0, 100); ax[0].set_xlim(0, 25)
ax[1].set_xlabel('Distance to goal (m)'); ax[1].set_ylabel('Away steps (%)'); ax[1].set_ylim(0, None); ax[1].set_xlim(0, 8)
for a, l in zip(ax, 'ab'): a.set_title('(%s)' % l, fontsize=7, pad=2); a.grid(alpha=0.25, lw=0.4)
ax[0].legend(frameon=False, fontsize=6, loc='lower right', handlelength=1.6)
fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(OUT + 'fig_progress.png', facecolor='white')
# Table III: value probe on 3000 pooled states, uncrowded = nearest-human gap > 1 m (definitions as in mech/analyze.py)
def vm(q, pr, sel):
    q, pr = q[sel], pr[sel]; back = (pr[np.arange(len(q)), q.argmax(1)] < 0).mean()
    pair = np.mean([(qq[pp < -1e-6][:, None] > qq[pp > 1e-6][None, :]).mean() for qq, pp in zip(q, pr)]); return back * 100, pair * 100
rows = []
for nm, g, key in (('SARL', 'base', 'q'), ('SARL, $v{=}0$', 'base', 'q_zero'), ('VIV', 'viv', 'q')):
    r = []
    for s in SEEDS:
        z = np.load(M + 'vp/%s-s%d.npz' % (g, s)); u = z['dmin'] > 1.0
        r.append(vm(z[key], z['progress'], np.ones(len(u), bool)) + vm(z[key], z['progress'], u))
    m, sd = np.mean(r, 0), np.std(r, 0, ddof=1)
    rows.append('%s & ' % nm + ' & '.join('$%.1f\\pm%.1f$' % (a, b) for a, b in zip(m, sd)) + ' \\\\')
chg, dab, gap = [], [], []
for s in SEEDS:  # uncrowded states: how often the velocity term changes the argmax, and its size vs the top-2 gap of zero-velocity values
    z = np.load(M + 'vp/base-s%d.npz' % s); u = z['dmin'] > 1.0; q, qz = z['q'][u], z['q_zero'][u]; srt = np.sort(qz, 1)
    chg.append((q.argmax(1) != qz.argmax(1)).mean() * 100); dab.append(np.abs(q - qz).mean()); gap.append((srt[:, -1] - srt[:, -2]).mean())
log.append('MECH uncrowded argmax changed %.4f %% ; velocity term / top-2 gap %.4f' % (np.mean(chg), np.mean(dab) / np.mean(gap)))
for nm, g, c, col, ls in G:  # per-seed success (Table IV), seeds in SEEDS order
    log.append('PERSEED %s & ' % nm + ' & '.join('%.1f' % (sum(e['res'] == 'S' for e in pickle.load(open(M + 'runs/%s-s%d-%s.pkl' % (g, s, c), 'rb'))['eps']) / 5) for s in SEEDS) + ' \\\\')
cr = []
for s in SEEDS:  # crowded states (nearest-human gap <= 1 m): away argmax with and without the velocity term, and top-2 gap
    z = np.load(M + 'vp/base-s%d.npz' % s); u = z['dmin'] <= 1.0; q, qz, pr = z['q'][u], z['q_zero'][u], z['progress'][u]; i = np.arange(len(q)); srt = np.sort(qz, 1)
    cr.append([(pr[i, q.argmax(1)] < 0).mean() * 100, (pr[i, qz.argmax(1)] < 0).mean() * 100, (srt[:, -1] - srt[:, -2]).mean()])
log.append('CROWDED away argmax %.4f zeroed %.4f ; top-2 gap crowded %.5f uncrowded %.5f' % (*np.mean(cr, 0), np.mean(gap)))
log += ['TABLE3 cols: away-argmax all, away-above-toward all, away-argmax uncrowded, away-above-toward uncrowded'] + rows
open(OUT + 'figsrc/fig_progress_numbers.txt', 'w').write('\n'.join(log) + '\n'); print('\n'.join(log))
