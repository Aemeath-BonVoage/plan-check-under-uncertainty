"""第五步的结果图。先运行 part13_defer.py 和 part14_check.py。"""
import ast, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fig2 import INK, SOFT, GRID, finish

read = lambda n: list(csv.DictReader(open(f'结果/第五步_{n}.csv', encoding='utf-8-sig')))
WAY = {'标记': ('#3F8FC0', 's', 0.92), '槽位': ('#D9902F', '^', 1.12), '边缘': ('#63065F', 'o', 1)}
MODEL = {'规则次序': ('规则次序\n（8000 块地面）', '#404652', 'v', 1.08), 'Claude Opus 5.6': ('Opus 5.6', '#63065F', 'o', 1), 'Claude Sonnet 5.6': ('Sonnet 5.6', '#3F8FC0', 's', 0.92), 'Claude Haiku 5.5': ('Haiku 5.5', '#D9902F', '^', 1.12), 'DeepSeek Flash': ('DeepSeek Flash', '#9AA0A8', 'D', 0.86)}
U = dict(fs=7, ms=4.6, mew=0.9, lw=0.9, ci=1.1, grid=0.5, axis=0.6, pad=3.5)


def draw():
    fig = plt.figure(figsize=(183 / 25.4, 78 / 25.4)); a, b, c = axes = [fig.add_axes([x, 0.16, w, 0.67]) for x, w in ((0.125, 0.225), (0.505, 0.2), (0.77, 0.2))]
    T = {r['组']: r for r in read('耗时区间')}; y = 0; ticks = []
    for w, (col, mk, s) in WAY.items():
        for g, full in (('固定倍数', False), ('在线校正', True)):
            r = T[f'{w}，{g}']; v, q = float(r['定位耗时_s每墙']), ast.literal_eval(r['区间']); a.plot(q, [y, y], color=col, lw=U['ci'], zorder=3); a.plot(v, y, marker=mk, ms=U['ms'] * s, mfc=col if full else 'white', mec=col, mew=U['mew'], zorder=4); a.text(v + 0.9, y, f'{v:.1f}', ha='left', va='center', fontsize=U['fs'], color=INK); ticks.append((y, f'{w}，{g}')); y += 1
        y += 0.4
    a.set(xlim=(28, 50), ylim=(y - 0.8, -0.6), xticks=(30, 35, 40, 45), yticks=[t[0] for t in ticks]); a.set_yticklabels([t[1] for t in ticks]); a.set_xlabel('每面墙的定位耗时/s', fontsize=U['fs'], color=SOFT)
    D = read('地面_比较') + read('串联_比较')
    for ax, pair, title, lim, tk in ((b, '边缘，在线校正 − 标记，在线校正', '观测位置：边缘与标记之差/%', (-37, 2), (-30, -20, -10, 0)), (c, '标记，在线校正 − 标记，固定倍数', '误差校正：在线与固定之差/%', (-10, 1), (-10, -5, 0))):
        for i, (m, (n, col, mk, s)) in enumerate(MODEL.items()):
            r = next(r for r in D if r['数据'] == m and r['比较'] == pair); q = ast.literal_eval(r['区间']); ax.plot(q, [i, i], color=col, lw=U['ci'], zorder=3); ax.plot(float(r['相对_%']), i, marker=mk, ms=U['ms'] * s, color=col, zorder=4)
        ax.axvline(0, color=INK, lw=0.6); ax.axvline(-5, color=INK, lw=0.8, ls='--', zorder=1); ax.set(xlim=lim, ylim=(4.6, -0.6), xticks=tk, yticks=range(5)); ax.set_xticklabels([str(t).replace('-', '−') for t in tk]); ax.set_yticklabels([v[0] for v in MODEL.values()] if ax is b else []); ax.set_xlabel(title, fontsize=U['fs'], color=SOFT)
    finish(axes, U)
    for ax in axes: ax.spines['left'].set_visible(False); ax.grid(axis='x', color=GRID, lw=U['grid']); ax.set_axisbelow(True)
    h = [plt.Line2D([], [], ls='none', color=v[0], marker=v[1], ms=U['ms'] * v[2]) for v in WAY.values()]; fig.legend(h, list(WAY), ncol=3, frameon=False, fontsize=U['fs'], loc='upper left', bbox_to_anchor=(0.117, 0.975), handletextpad=0.2, columnspacing=0.9, borderaxespad=0)
    h = [plt.Line2D([], [], ls='none', color=SOFT, marker='o', ms=U['ms'], mfc=f) for f in ('white', SOFT)]; fig.legend(h, ['固定倍数', '在线校正'], ncol=2, frameon=False, fontsize=U['fs'], loc='upper left', bbox_to_anchor=(0.117, 0.91), handletextpad=0.2, columnspacing=0.9, borderaxespad=0)
    fig.legend([plt.Line2D([], [], color=INK, lw=0.8, ls='--')], ['判据：减少 5%'], frameon=False, fontsize=U['fs'], loc='upper left', bbox_to_anchor=(0.5, 0.975), handlelength=1.8, handletextpad=0.5, borderaxespad=0)
    for x, t in zip((0.012, 0.395, 0.745), 'abc'): fig.text(x, 0.975, t, fontsize=9, fontweight='bold', family='Arial', va='top')
    for e in ('png', 'pdf'): fig.savefig(f'结果/结果图_第五步.{e}', dpi=600 if e == 'png' else None)
    return fig


if __name__ == '__main__': draw()
