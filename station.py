"""第五步：观测位置的选择。次序由计划给出，何处观测、返回还是暂缓由执行程序决定。

看不到标记的槽，可以先到别处观测标记再返回。可选的位置有三种：
标记  只到最近的标记处（第一至四步的做法）
槽位  标记处，以及能看到标记的其他槽位，取离目标槽最近的
边缘  另外允许停在标记视野的边缘（留 0.02 m 余量），不限于槽位
"""
import params as P
from checker import allowed, in_view
from online import ok

WAYS = ('标记', '槽位', '边缘')


def seen(tags, x): return min((t for t, u in tags.items() if in_view(x, u)), key=lambda t: abs(tags[t] - x), default=None)


def spots(task, n, way):
    """观测位置，离目标槽最近的一个：(离目标槽的距离, 坐标, 名称)。名称为 None 表示不是槽位或标记。"""
    s, tags = task['槽'][n]['u'], task['标记']; c = [(abs(u - s), u, t) for t, u in tags.items()]
    if way != '标记': c += [(abs(v['u'] - s), v['u'], m) for m, v in task['槽'].items() if m != n and seen(tags, v['u'])]
    if way == '边缘': c += [(abs(x - s), x, None) for u in tags.values() for x in (u + P.VIEW[0] + 0.02, u + P.VIEW[1] - 0.02) if x >= 0]
    return min(c, key=lambda a: (round(a[0], 9), a[1]))


def feasible(task, n, way):
    """标称误差增长下，最好的情况能不能切。"""
    s = task['槽'][n]; return allowed(0.0 if seen(task['标记'], s['u']) else spots(task, n, way)[0], s['u'], s['T'], True)


def rule_plan(task, way):
    """规则程序的计划（标记、槽位两种）：能切的按次序切，切不了的暂缓。"""
    S = lambda a, o=None: {'动作': a, '对象': o}; plan, u, L, out = [S('收臂'), S('精对位', 'T0')], 0.0, 0.0, False
    for n in task['要求']:
        s = task['槽'][n]; vis = seen(task['标记'], s['u'])
        if not feasible(task, n, way): plan.append(S('暂缓', n)); continue
        if out: plan.append(S('收臂')); out = False
        if allowed(L + abs(s['u'] - u), s['u'], s['T'], True): L += abs(s['u'] - u); plan.append(S('到站', n))
        elif vis: L = 0.0; plan += [S('到站', n), S('看标记', vis)]
        else: L, x, name = spots(task, n, way); plan += [S('到站', name), S('看标记', seen(task['标记'], x)), S('到站', n)]
        u = s['u']; plan.append(S('切割', n)); out = True
    return plan


def drive(walls, method, way, trace=None, edge=1.0):
    """walls = [(任务, 次序, 倍数 k, 偏差 b, {槽: 随机数}), ...]。返回每面墙的 [观测, 返回, 暂缓, 切割, 超差]。

    edge：在视野边缘观测时，真实误差是平时的几倍，检查程序不知道。
    """
    g, out = method.start(walls[0][2]), []
    for t, order, k, b, z in walls:
        q = k * P.TRUE_VAR_PER_M; u = d = 0.0; x = z['精对位'] * P.TRUE_SEEN_SD; look = back = defer = cut = over = 0; acts = []
        for n in order:
            s, T = t['槽'][n]['u'], t['槽'][n]['T']; vis = seen(t['标记'], s); far = abs(s - u); e = z[n]
            if vis:
                if not ok(g.m, 0.0, s, T): defer += 1; continue
                x += e[0] * (q * far) ** 0.5; new = e[1] * P.TRUE_SEEN_SD; g.see(new - x, d + far); x, d, u = new, 0.0, s; look += 1; acts.append((s, True))
            elif ok(g.m, d + far, s, T): x += e[0] * (q * far) ** 0.5; d += far; u = s; acts.append((s, False))
            else:
                rest, p, name = spots(t, n, way)
                if not ok(g.m, rest, s, T): defer += 1; continue
                go = abs(p - u); x += e[0] * (q * go) ** 0.5; new = e[1] * P.TRUE_SEEN_SD * (1.0 if name else edge); g.see(new - x, d + go); x, d, u = new + e[2] * (q * rest) ** 0.5, rest, s; back += 1; acts += [(p, True), (s, False)]
            if not ok(g.m, d, s, T): defer += 1; continue
            cut += 1; over += abs(b * s + x) > T; acts.append((n, '切'))
        out.append((look, back, defer, cut, over))
        if trace is not None: trace.append((t, k, acts))
    return out
