# VIV method figure, single column, illustrative style (pastel 3D tokens, pill labels, hollow arrows, serif text).
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, FancyArrow, Circle
OUT = '/path/to/work/viv_jas_letter/fig_method.png'  # copy of viv-letter-fig/fig_method_v3.py; only label sizes/colors/positions and dpi changed
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix'})
fig = plt.figure(figsize=(3.45, 2.07), dpi=600); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(7, 67); ax.axis('off'); ax.set_aspect('equal')
K = '#333333'
def shade(c, f):
    c = np.array(matplotlib.colors.to_rgb(c)); return tuple(np.clip(c * f if f < 1 else c + (1 - c) * (f - 1), 0, 1))
def cub(x, y, w, h, c, d=2.2, ghost=False):
    pts = dict(front=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
               top=[(x, y + h), (x + d, y + h + d * .8), (x + w + d, y + h + d * .8), (x + w, y + h)],
               side=[(x + w, y), (x + w + d, y + d * .8), (x + w + d, y + h + d * .8), (x + w, y + h)])
    for k, f in (('side', .8), ('top', 1.35), ('front', 1.0)):
        if ghost: ax.add_patch(Polygon(pts[k], closed=True, fc='white', ec='#9a9a9a', lw=.5, ls=(0, (2, 1.2)), zorder=3))
        else: ax.add_patch(Polygon(pts[k], closed=True, fc=shade(c, f), ec='#4a4a4a', lw=.4, zorder=3))
def pill(x, y, w, h, s, fc, fs=6.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={h/2}', fc=fc, ec='#555', lw=.5, zorder=3))
    ax.text(x + w / 2, y + h / 2, s, ha='center', va='center', fontsize=fs, color='#222', zorder=4)
def harrow(x, y, dx, dy):
    ax.add_patch(FancyArrow(x, y, dx, dy, width=1.1, head_width=3.0, head_length=2.4, length_includes_head=True, fc='white', ec=K, lw=.55, zorder=4))
def lab(x, y, s, fs=6.2, color='#222', **k): ax.text(x, y, s, fontsize=fs, color=color, zorder=5, **k)

# row 1: crowd state -> candidate actions -> one-step propagation (plain pills, no pictograms)
pill(1, 58.5, 19, 7, r'Crowd state $s_t$', '#eeeeee')
harrow(20.8, 62, 4.2, 0)
pill(25.8, 58.5, 22, 7, r'81 actions $a\in\mathcal{A}$', '#eeeeee')
harrow(48.6, 62, 4.2, 0)
pill(53, 58.5, 30, 7, 'One-step propagation', '#e3ebf6')
lab(72.5, 53.2, r'robot velocity $=a$', ha='right', fs=7.0, color='#222', style='italic')
lab(72.5, 48.6, r'humans: const. vel.', ha='right', fs=7.0, color='#222', style='italic')

# row 2 (right to left): propagated state tokens -> network -> value
harrow(76, 58, 0, -9.5)
# robot state tokens
names = [r'$d_g$', r'$v_{\rm pref}$', r'$\theta$', r'$r$', r'$v_x$', r'$v_y$']
x0 = 56
for k, n in enumerate(names):
    g = k >= 4; cub(x0 + k * 6.2, 38, 4.6, 6, '#a9c0e2', ghost=g)
    lab(x0 + k * 6.2 + 2.3, 34.7, n, ha='center', va='center', fs=7.0, color='#555' if g else '#222')
lab(87.2, 30.0, 'removed by VIV', ha='center', fs=7.0, color='#222', style='italic')
lab(66, 30.0, r'robot $\hat s^r$', ha='center', fs=7.0)
# human tokens
hx0 = 30
for k, n in enumerate([r'$1$', r'$2$', r'$N$']):
    cub(hx0 + k * 6.2 if k < 2 else hx0 + 2 * 6.2 + 4.2, 38, 4.6, 6, '#d2d2d2')
ax.text(hx0 + 2 * 6.2 + 1.6, 41, r'$\cdots$', fontsize=6, ha='center', va='center', color='#444')
lab(hx0 + 9, 30.0, r'humans $\hat s^h_i$', ha='center', fs=7.0)
harrow(28.5, 41, -3.5, 0)
# value network block (translucent gradient slab)
gx, gy, gw, gh = 2, 33, 21, 15
grad = np.linspace(0, 1, 64)[None, :]
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('g', ['#eef2f8', '#dce5f2'])
ax.imshow(grad, extent=(gx, gx + gw, gy, gy + gh), cmap=cmap, aspect='auto', zorder=2, alpha=.95)
ax.add_patch(Polygon([(gx, gy + gh), (gx + 3, gy + gh + 2.4), (gx + gw + 3, gy + gh + 2.4), (gx + gw, gy + gh)], fc='#f4f6fa', ec='none', zorder=2))
ax.add_patch(Polygon([(gx + gw, gy), (gx + gw + 3, gy + 2.4), (gx + gw + 3, gy + gh + 2.4), (gx + gw, gy + gh)], fc='#c5d3e8', ec='none', zorder=2))
lab(gx + gw / 2, gy + gh / 2 + 2.6, 'SARL value', ha='center', va='center', fs=7.0, color='#333')
lab(gx + gw / 2, gy + gh / 2 - 2.6, r'network $V_\phi$', ha='center', va='center', fs=7.0, color='#333')
lab(gx + gw / 2 + 4.0, 27.6, 'pairwise MLP + attention', ha='center', fs=7.0, color='#222', style='italic')

# row 3: score and select
harrow(12.5, 25, 0, -6)
pill(0.5, 10.5, 43, 7, r'$R(s_t,a)+\gamma^{\Delta t\,v_{\rm pref}}V_\phi(\Pi\,\hat s(a))$', '#e3ebf6', fs=6.9)
harrow(43.5, 14, 5.5, 0)
pill(50.5, 10.5, 25, 7, r'$a_t=\arg\max_{a\in\mathcal{A}}$', '#eeeeee', fs=6.9)
harrow(76.5, 14, 5.5, 0)
pill(83, 10.5, 16, 7, r'Execute $a_t$', '#eeeeee')
fig.savefig(OUT, facecolor='white'); print('ok')
