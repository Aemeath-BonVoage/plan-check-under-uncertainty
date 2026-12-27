"""第二步的结果图：报告用三联图，汇报用两联图。先运行 part6_summary.py 和 part7_confirm.py。

颜色和形状表示模型，两张图里一致；空心、实心表示两种反馈。四种颜色在红、绿、蓝三种色盲模拟下都能分开。
(a) 的区间按 Wilson 公式计算，(b)(c) 的区间按任务整组重抽样得到，均为 95 % 置信区间。
"""
import ast, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, SOFT, AXIS, GRID = '#2A2430', '#5F6470', '#8D919B', '#E4E2E6'
MODEL = {'Claude Opus 5.6': ('Opus 5.6', '#63065F', 'o', 1), 'Claude Sonnet 5.6': ('Sonnet 5.6', '#3F8FC0', 's', 0.92),
         'Claude Haiku 5.5': ('Haiku 5.5', '#D9902F', '^', 1.12), 'DeepSeek Flash': ('DeepSeek Flash', '#9AA0A8', 'D', 0.86)}
FEED = {'②': '仅告知未通过', '③': '告知超差的步骤'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Noto Sans SC', 'Microsoft YaHei', 'SimHei', 'Arial'], 'axes.unicode_minus': False, 'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'text.color': INK})
read = lambda n: list(csv.DictReader(open(f'结果/{n}.csv', encoding='utf-8-sig')))
G, F, C = read('现场_各组'), read('现场_第一份步骤'), {r['模型']: r for r in read('验证_结果')}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n; m, h = (p + z * z / 2 / n) / d, z / d * (p * (1 - p) / n + z * z / 4 / n / n) ** 0.5
    return max(0, 100 * (m - h)), 100 * (m + h)


def mark(ax, x, y, m, u, full=True, **k):
    _, col, mk, r = MODEL[m]; ax.plot(x, y, ls='none', marker=mk, ms=u['ms'] * r, mfc=col if full else 'white', mec=col, mew=u['mew'], zorder=4, **k)


def rejected(ax, u):
    """初始计划未通过检查的比例；四个模型左右错开，免得区间重叠"""
    for m, dx in zip(MODEL, (-0.075, -0.025, 0.025, 0.075)):
        col, rows = MODEL[m][1], [r for r in F if r['模型'] == m]; x = [float(r['误差倍数']) + dx for r in rows]; y = [float(r['被拦下_%']) for r in rows]
        ax.plot(x, y, color=col, lw=u['lw'], alpha=0.45, zorder=2)
        for a, r in zip(x, rows): ax.plot([a, a], wilson(int(r['第一份被拦下']), int(r['任务数'])), color=col, lw=u['ci'], solid_capstyle='butt', zorder=3)
        mark(ax, x, y, m, u)
    n = {float(r['误差倍数']): r['任务数'] for r in F}
    ax.set(xlim=(0.86, 2.14), ylim=(-3, 60), xticks=(1, 1.5, 2), yticks=(0, 20, 40, 60)); ax.set_xticklabels([f'{t}\n$n$ = {n[k]}' for k, t in ((1, '标称值'), (1.5, '1.5 倍'), (2, '2 倍'))]); ax.grid(axis='y', color=GRID, lw=u['grid'])


def intervals(ax, y, m, vals, u):
    """一个模型两行：上为仅告知未通过（空心），下为告知超差的步骤（实心）"""
    for (v, q), dy, full in zip(vals, (-0.18, 0.18), (False, True)): ax.plot(q, [y + dy] * 2, color=MODEL[m][1], lw=u['ci'], solid_capstyle='butt', zorder=3); mark(ax, v, y + dy, m, u, full)


def rows_axis(ax, u, xlim, ticks, names, bottom):
    ax.set(xlim=xlim, ylim=(bottom, -0.6), xticks=ticks, yticks=[y for y, _ in names]); ax.set_yticklabels([n for _, n in names]); ax.spines['left'].set_visible(False)


def finish(axes, u):
    for ax in axes:
        ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False); ax.spines[['left', 'bottom']].set(color=AXIS, linewidth=u['axis']); ax.tick_params(length=0, colors=SOFT, labelsize=u['fs'], pad=u['pad'])
    for ax in axes[1:]: ax.tick_params(axis='y', labelcolor=INK)


def legends(fig, u, xy_model, xy_feed, cols):
    dot = lambda c, k, full, r=1: plt.Line2D([], [], ls='none', marker=k, ms=u['ms'] * r, mfc=c if full else 'white', mec=c, mew=u['mew'])
    k = dict(frameon=False, fontsize=u['fs'], handletextpad=0.1, borderaxespad=0, borderpad=0, loc='upper left')
    fig.legend([dot(c, s, True, r) for _, c, s, r in MODEL.values()], [v[0] for v in MODEL.values()], ncol=cols, bbox_to_anchor=xy_model, columnspacing=1.1, labelspacing=0.35, **k)
    fig.legend([dot(SOFT, 'o', False), dot(SOFT, 'o', True)], list(FEED.values()), ncol=2, bbox_to_anchor=xy_feed, columnspacing=1.4, **k)


num = lambda s: float(s) + 0.0 if abs(float(s)) >= 0.05 else 0.0
span = lambda q: f'{q[0]:.1f}～{q[1]:.1f}'.replace('-', '−')
CI = {m: [(float(r[g + '完成率_%']), ast.literal_eval(r[g + '区间'])) for g in FEED] for m, r in C.items()}
CONF = [m for m in MODEL if m in C]


def report():
    u = dict(fs=7, ms=4.6, mew=0.9, lw=0.9, ci=1.1, grid=0.5, axis=0.6, pad=3.5); W, H = 183 / 25.4, 88 / 25.4
    fig = plt.figure(figsize=(W, H)); a, b, c = axes = [fig.add_axes([x, 0.175, 0.225, 0.645]) for x in (0.06, 0.4075, 0.755)]
    rejected(a, u); a.set_xlabel('现场误差增长', fontsize=u['fs'], color=SOFT)
    y, names, ticks = 0, [], (80, 85, 90, 95, 100)
    for title, data in (('现场误差增长为 1.5 倍', {m: [next((float(r['完成率_%']), (float(r['下限']), float(r['上限']))) for r in G if r['模型'] == m and float(r['误差倍数']) == 1.5 and r['组'] == g) for g in FEED] for m in MODEL}), ('2 倍（另取 120 个任务验证）', CI)):
        b.text(80.3, y - 0.85, title, fontsize=u['fs'], fontweight='bold', va='center')
        for m in [m for m in MODEL if m in data]: intervals(b, y, m, data[m], u); names.append((y, MODEL[m][0])); y += 1
        b.vlines(ticks, y - len(data) - 0.42, y - 0.58, color=GRID, lw=u['grid'], zorder=1); y += 1.1      # 网格线只画在每组数据后面
    rows_axis(b, u, (80, 101), ticks, names, y - 1.45); b.set_ylim(y - 1.45, -1.4); b.set_xlabel('任务完成率/%', fontsize=u['fs'], color=SOFT)
    for y, m in enumerate(CONF):
        p, q = (float(C[m][g + '每刀都看_%']) for g in FEED); c.plot([p, q], [y, y], color=MODEL[m][1], lw=1.4, alpha=0.4, zorder=2); mark(c, p, y, m, u, False); mark(c, q, y, m, u)
        for v, s in ((min(p, q), -1), (max(p, q), 1)): c.text(v + 3 * s, y, f'{v:.0f}', ha='right' if s < 0 else 'left', va='center', fontsize=u['fs'])
        c.text(100, y + 0.36, f"差 {float(C[m]['每刀都看 ②−③']):.1f}（{span(ast.literal_eval(C[m]['每刀都看区间']))}）", ha='right', va='center', fontsize=6.5, color=SOFT)
    rows_axis(c, u, (40, 101), (40, 60, 80, 100), [(y, f"{MODEL[m][0]}\n$n$ = {C[m]['第一份被拦下']}") for y, m in enumerate(CONF)], 2.7); c.set_xlabel('修改后每次切割前均观测标记的比例/%', fontsize=u['fs'], color=SOFT)
    a.set_ylabel('初始计划未通过检查的比例/%', fontsize=u['fs'], color=SOFT); finish(axes, u); legends(fig, u, (0.06, 0.975), (0.4075, 0.975), 2)
    for ax, x, t in zip(axes, (0.012, 0.325, 0.675), 'abc'): fig.text(x, 0.975, t, fontsize=9, fontweight='bold', family='Arial', va='top')
    for e in ('png', 'pdf'): fig.savefig(f'结果/结果图_第二步.{e}', dpi=600 if e == 'png' else None)
    return fig


def slide():
    """正文宽 1680 px，1 px 对应 0.72 点；字号都不小于 24 px"""
    u = dict(fs=24 * 0.72, ms=10.5, mew=2, lw=2, ci=2.6, grid=1, axis=1.2, pad=9); W, H = 1680, 600
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100); a, b = axes = [fig.add_axes([x / W, 0.19, w / W, 0.585]) for x, w in ((60, 630), (930, 370))]
    text = lambda x, y, s, **k: fig.text(x / W, 1 - y / H, s, **{'fontsize': u['fs'], 'color': SOFT, 'va': 'center', **k})
    rejected(a, u); text(0, 72, '初始计划未通过检查的比例/%'); text(375, 584, '现场误差增长', ha='center')
    for y, m in enumerate(CONF): intervals(b, y, m, CI[m], u)
    b.vlines((80, 90, 100), -0.6, 2.6, color=GRID, lw=u['grid'], zorder=1); rows_axis(b, u, (80, 101), (80, 90, 100), [(y, MODEL[m][0]) for y, m in enumerate(CONF)], 2.6); text(800, 72, '现场误差增长为标称值 2 倍时的任务完成率/%'); text(1680, 118, '差值（95% 置信区间）', ha='right')
    for y, m in enumerate(CONF):
        big = ast.literal_eval(C[m]['完成率区间'])[0] > 0
        for (v, _), dy in zip(CI[m], (-0.18, 0.18)): b.text(102.6, y + dy, f'{v:.1f}', va='center', fontsize=u['fs'], color=INK)
        b.annotate(f"{num(C[m]['完成率 ③−②']):.1f}（{span(ast.literal_eval(C[m]['完成率区间']))}）", (1680 / W, y), xycoords=('figure fraction', 'data'), ha='right', va='center', fontsize=u['fs'], color=INK if big else SOFT, fontweight='bold' if big else 'normal')
    finish(axes, u); legends(fig, u, (0, 0.985), (930 / W, 0.985), 4)
    fig.savefig('结果/汇报图_第二步.png', dpi=200)
    return fig


if __name__ == '__main__': report(); slide()
