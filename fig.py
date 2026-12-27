"""结果图。先运行 part1_records.py、part2_rl.py 和 example.py。"""
import csv, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import params as P
from policies import COST

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Arial'], 'mathtext.fontset': 'stix', 'axes.unicode_minus': False, 'pdf.fonttype': 42,
                     'font.size': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
BUY, GOLD, DGOLD, GREY, INK, PALE = '#63065F', '#B88029', '#80540F', '#8D919B', '#2A2430', '#F4EDF4'
read = lambda n: list(csv.DictReader(open(n, encoding='utf-8-sig')))
fig = plt.figure(figsize=(183 / 25.4, 112 / 25.4))
a, b, c = fig.add_axes([0.075, 0.545, 0.36, 0.385]), fig.add_axes([0.60, 0.545, 0.375, 0.385]), fig.add_axes([0.135, 0.105, 0.84, 0.25])

# (a) 到站记录：检查放行与实际误差
R = read('数据/到站记录.csv'); x = np.array([2 * float(r['σ_u']) for r in R]); y = np.array([abs(float(r['误差_u'])) for r in R]); s = np.array([r['看到标记'] == '1' for r in R])
miss = (x <= 3) & (y > 3)
a.axhspan(3, 9, xmax=3 / 7, color='#F6ECDC', lw=0); a.axhline(3, color=INK, lw=0.7, ls=(0, (4, 2))); a.axvline(3, color=INK, lw=0.7, ls=(0, (4, 2)))
a.plot(x[s], y[s], 'o', ms=2.4, color=GREY, alpha=0.5, mew=0); a.plot(x[~s & ~miss], y[~s & ~miss], 'o', ms=3, color=BUY, alpha=0.75, mew=0); a.plot(x[miss], y[miss], 'D', ms=4.4, color=GOLD, mec='white', mew=0.5)
a.set(xlim=(0, 7), ylim=(0, 9), xticks=range(0, 8), yticks=(0, 3, 6, 9), xlabel='检查程序算出的误差范围 $2\\sigma$/mm', ylabel='实际沿墙误差/mm')
a.text(0.15, 8.75, f'放行，但实际\n超差：{miss.sum()} 站', color=DGOLD, fontsize=7.2, va='top'); a.text(6.9, 8.75, f'拦下，实际超差：{((x > 3) & (y > 3)).sum()} 站', color=INK, fontsize=7.2, va='top', ha='right')
a.legend([plt.Line2D([], [], ls='none', marker='o', ms=3.2, color=q, mew=0) for q in (GREY, BUY)], ['看得到标记的站', '看不到标记的站'], ncol=2, frameon=False, fontsize=7.2, loc='lower left', bbox_to_anchor=(0, 0.99), handletextpad=0.2, columnspacing=1.2, borderaxespad=0)

# (b) 每面墙的额外时间
T = {r['做法']: r for r in read('结果/第二部分_各做法.csv')}; names = ('每站都看', '调过的阈值', 'Q-learning', '最优参考'); yy = []
for g, tag in enumerate(('原始', '校正')):
    for k, n in enumerate(names):
        r = T[f'{n}，{tag} σ 检查']; v = float(r['额外时间_s']); p = g * 4.9 + k; yy.append(p); q = n == 'Q-learning'
        b.barh(p, v, 0.68, color=BUY if q else ('white' if n == '最优参考' else '#C9CBD1'), edgecolor=GREY if n == '最优参考' else 'none', lw=0.7, ls='--' if n == '最优参考' else '-')
        b.text(v + 1.8, p, f'{v:.1f}', va='center', fontsize=7, color=BUY if q else INK, fontweight='bold' if q else 'normal')
    b.text(0, g * 4.9 - 0.78, f'按{"滤波器给出的" if g == 0 else "校正后的"} $\\sigma$ 检查', fontsize=7.4, fontweight='bold', color=INK, va='center')
b.set(ylim=(8.5, -1.3), xlim=(0, 132), yticks=yy, xticks=(0, 40, 80, 120), xlabel='每面墙为定位多花的时间/s'); b.set_yticklabels(names * 2); b.tick_params(axis='y', length=0)

# (c) 一面墙上的两种做法（example.py 选的）
E = json.load(open('结果/例子.json', encoding='utf-8')); U, TOL, A = E['u'], E['T'], (E['阈值'], E['Q']); cost = lambda z: sum(COST[i] for i in z)
for t in [q for q in E['标记'] if q + P.VIEW[0] < 2.24]: c.axvspan(max(t + P.VIEW[0], 0), min(t + P.VIEW[1], 2.24), color='#E9DDE9', lw=0)
for row, (n, z) in enumerate((('调过的阈值', A[0]), ('Q-learning', A[1]))):
    c.plot([0, 2.24], [row, row], color=GREY, lw=0.5, zorder=1)
    for act, m, col, ms in ((0, 'o', GREY, 3.2), (1, 'o', BUY, 6), (2, '^', GOLD, 6.5), (3, 'x', INK, 5)):
        c.plot([u for u, q in zip(U, z) if q == act], [row] * z.count(act), m, color=col, ms=ms, mec=col if act == 3 else 'white', mew=1.2 if act == 3 else 0.4, zorder=3, ls='none')
    c.text(2.29, row, f'{cost(z):.1f} s', va='center', fontsize=7.4, color=BUY if row else INK, fontweight='bold')
for u, t in zip(U, TOL): c.text(u, 1.62, f'{t:g}', ha='center', va='center', fontsize=6.8, color=INK)
c.set(xlim=(0, 2.46), ylim=(1.95, -0.62), yticks=(0, 1, 1.62), xlabel='离参考标记的距离 $u$/m', xticks=(0, 0.5, 1, 1.5, 2)); c.set_yticklabels(['调过的阈值', 'Q-learning', '允许误差/mm']); c.tick_params(axis='y', length=0)
h = [plt.Line2D([], [], ls='none', marker=m, color=col, ms=ms, mec='white', mew=0.4) for m, col, ms in (('o', GREY, 3.2), ('o', BUY, 6), ('^', GOLD, 6.5))] + [plt.Rectangle((0, 0), 1, 1, color='#E9DDE9')]
c.legend(h, ['直接切', '看标记再切', '返回标记再切', '看得到标记的范围'], ncol=4, frameon=False, fontsize=7.2, loc='lower left', bbox_to_anchor=(0, 0.985), handletextpad=0.4, columnspacing=1.6, borderaxespad=0)
for k, (z, dx) in enumerate(((a, -0.02), (b, -0.02), (c, -0.02))):
    z.spines[['top', 'right']].set_visible(False); z.text(dx, 1.05 if k < 2 else 1.16, 'abc'[k], transform=z.transAxes, fontsize=9, fontweight='bold', family='Arial', ha='right', va='bottom')
b.spines['left'].set_visible(False); c.spines['left'].set_visible(False)
for e in ('png', 'pdf'): fig.savefig(f'结果/结果图.{e}', dpi=300)
