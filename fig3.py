"""第三步的结果图。先运行 part8_online.py 和 part9_check.py。颜色和形状表示方法，三个分图一致。"""
import ast, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fig2 import AXIS, INK, SOFT, GRID, finish

read = lambda n: list(csv.DictReader(open(f'结果/第三步_{n}.csv', encoding='utf-8-sig')))
STYLE = {'不校正': ('#9AA0A8', 'D', 0.86), '固定倍数': ('#3F8FC0', 's', 0.92), '超限报警': ('#D9902F', '^', 1.12), '在线校正': ('#63065F', 'o', 1), '已知倍数': ('#404652', 'v', 1.08)}
U = dict(fs=7, ms=4.6, mew=0.9, lw=0.9, ci=1.1, grid=0.5, axis=0.6, pad=3.5)


def draw():
    fig = plt.figure(figsize=(183 / 25.4, 84 / 25.4)); a, b, c = axes = [fig.add_axes([x, 0.16, 0.225, 0.62]) for x in (0.065, 0.4, 0.735)]
    lab = lambda ax, x, y=None: (ax.set_xlabel(x, fontsize=U['fs'], color=SOFT), y and ax.set_ylabel(y, fontsize=U['fs'], color=SOFT))
    E = read('倍数估计')
    for k, col, name in ((1.0, '#A98BA7', '真实倍数为 1'), (3.0, '#63065F', '真实倍数为 3')):
        r = [e for e in E if float(e['倍数']) == k]; x = [int(e['墙数']) for e in r]; f = lambda n: [float(e[n]) for e in r]
        a.fill_between(x, f('第10百分位'), f('第90百分位'), color=col, alpha=0.18, lw=0); a.plot(x, f('中位数'), color=col, lw=1.3, ls='-' if k == 3 else '--', label=name)
    a.axhline(1, color=INK, lw=0.6, ls=':'); a.set(xlim=(1, 12), ylim=(0, 1.6), xticks=(1, 3, 6, 9, 12), yticks=(0, 0.5, 1, 1.5)); a.grid(axis='y', color=GRID, lw=U['grid']); a.legend(frameon=False, fontsize=U['fs'], loc='lower left', bbox_to_anchor=(-0.02, 1.02), borderaxespad=0, handlelength=1.8, labelspacing=0.35)
    lab(a, '已完成的墙面数', '倍数估计值与真值之比')
    R = read('各倍数超差率')
    for (g, (col, mk, s)), dx in zip(STYLE.items(), (0, -0.05, -0.017, 0.017, 0.05)):
        r = [e for e in R if e['组'] == g]; x = [float(e['倍数']) + dx for e in r]; y = [float(e['超差率_%']) for e in r]
        b.plot(x, y, color=col, lw=U['lw'], alpha=0.5, zorder=2); b.vlines(x, [float(e['下限']) for e in r], [float(e['上限']) for e in r], color=col, lw=U['ci'], zorder=3); b.plot(x, y, ls='none', marker=mk, ms=U['ms'] * s, color=col, mec=col, zorder=4)
    b.axhline(1, color=INK, lw=0.8, ls='--', zorder=1)
    b.set_yscale('log'); b.set(xlim=(0.85, 3.15), ylim=(0.06, 10), xticks=(1, 1.5, 2, 3), yticks=(0.1, 1, 10)); b.set_yticklabels(['0.1', '1', '10']); b.minorticks_off(); b.grid(axis='y', color=GRID, lw=U['grid']); lab(b, '误差增长倍数', '超差率/%（对数坐标）')
    T = {e['组']: e for e in read('各组') if e['情形'] == '主要情形' and e['目标_%'] == '1.0'}; order = ['不校正', '固定倍数', '超限报警', '在线校正', '已知倍数']
    for y, g in enumerate(order):
        col, mk, s = STYLE[g]; v = float(T[g]['定位耗时_s每墙']); q = ast.literal_eval(T[g]['耗时区间']); c.plot(q, [y, y], color=col, lw=U['ci'], zorder=3); c.plot(v, y, marker=mk, ms=U['ms'] * s, mfc=col if g != '不校正' else 'white', mec=col, mew=U['mew'], zorder=4); c.text(v, y - 0.24, f'{v:.2f}', ha='center', va='bottom', fontsize=U['fs'], color=INK)
    c.set(xlim=(26, 36), ylim=(4.5, -0.7), xticks=(26, 28, 30, 32, 34, 36), yticks=range(5)); c.set_yticklabels(['不校正\n（超差率超标）'] + order[1:4] + ['已知倍数\n（参考）']); c.spines['left'].set_visible(False); lab(c, '每面墙的定位耗时/s')
    finish(axes, U); a.tick_params(axis='y', labelcolor=SOFT); b.tick_params(axis='y', labelcolor=SOFT)
    h = [plt.Line2D([], [], color=v[0], lw=U['lw'], marker=v[1], ms=U['ms'] * v[2]) for v in STYLE.values()] + [plt.Line2D([], [], color=INK, lw=0.8, ls='--')]
    fig.legend(h, list(STYLE) + ['目标 1%'], ncol=3, frameon=False, fontsize=U['fs'], loc='upper left', bbox_to_anchor=(0.362, 0.975), handlelength=1.6, columnspacing=0.9, handletextpad=0.5, borderaxespad=0)
    for x, t in zip((0.012, 0.335, 0.655), 'abc'): fig.text(x, 0.975, t, fontsize=9, fontweight='bold', family='Arial', va='top')
    for e in ('png', 'pdf'): fig.savefig(f'结果/结果图_第三步.{e}', dpi=600 if e == 'png' else None)
    return fig


if __name__ == '__main__': draw()
