"""第四步：按大语言模型写出的计划执行，执行过程中检查误差、增加观测或返回。规则见 判据_第四步.md。"""
import params as P
from checker import check_plan
from online import ok

FATAL = {'动作不存在', '对象不存在', '没有精对位', '没有到站', '违反规范', '重复', '没有收臂', '看不到标记', '参考标记不对'}
STOPS = 8                                        # 一条槽之前最多停靠几次，决定预先抽取多少随机数


def rejected(task, plan):
    """检查程序能发现的前提和规范问题。误差超限由执行程序处理，次序问题检查程序发现不了，都不算。"""
    if plan is None: return ['没有计划']
    cut = list(dict.fromkeys(s['对象'] for s in plan if s['动作'] == '切割' and s['对象'] in task['槽']))
    return sorted({b[1] for b in check_plan({**task, '要求': cut, '按顺序': False}, plan)} & FATAL) if cut else ['没有切割']


def parse(plan):
    """计划 → (精对位的位置, [(槽, [(停靠处, 是否观测), ...]), ...])。最后一个停靠处就是这条槽。"""
    align, legs, stops, at = None, [], [], 'T0'
    for s in plan:
        a, o = s['动作'], s.get('对象')
        if a == '到站': stops.append([o, False]); at = o
        elif a == '精对位' and align is None: align, stops = at, []
        elif a in ('看标记', '精对位'):
            if stops: stops[-1][1] = True
            else: stops.append([at, True])       # 离开之前先观测一次
        elif a == '切割':
            if not stops or stops[-1][0] != o: stops.append([o, False])
            legs.append((o, stops)); stops = []
    return align, legs


def execute(walls, method, check=True, trim=False, trace=None):
    """walls = [(任务, parse 的结果, 倍数 k, 偏差 b, {槽: 随机数}), ...]，同一块地面，倍数相同。

    返回每面墙的 [观测次数, 返回次数, 暂缓数, 切割数, 超差数, 路程]。
    check=False：按原计划执行。trim=True：允许删去已不需要的返回。
    """
    g, out = method.start(walls[0][2]), []
    for t, (align, legs), k, b, z in walls:
        pos = {**{n: s['u'] for n, s in t['槽'].items()}, **t['标记']}; tags, q = t['标记'], k * P.TRUE_VAR_PER_M
        u, d, x = pos[align], 0.0, z['精对位'] * P.TRUE_SEEN_SD; look = back = defer = cut = over = 0; way = u; at = align
        acts = [('收臂', None)] + ([('到站', align)] if align != 'T0' else []) + [('精对位', 'T0')]
        sees = lambda p: next((n for n in sorted(tags, key=lambda a: abs(tags[a] - p)) if P.VIEW[0] <= p - tags[n] <= P.VIEW[1]), None)

        def arrive(route):                       # 走完以后，离上次观测标记的路程
            v, e = u, d
            for n, want in route: e += abs(pos[n] - v); v = pos[n]; e = 0.0 if (want or check) and sees(v) else e
            return e
        for n, plan in legs:
            s, T, route = t['槽'][n]['u'], t['槽'][n]['T'], [tuple(p) for p in plan]
            if check:
                direct = [(n, True)]; near = min(tags, key=lambda a: abs(tags[a] - s)); back_first = route[:-1] + [(near, True), (n, True)]
                if trim and ok(g.m, arrive(direct), s, T): route = direct
                elif not ok(g.m, arrive(route), s, T):
                    if not ok(g.m, arrive(back_first), s, T): defer += 1; continue      # 返回以后仍不满足，暂缓，底盘不动
                    route = back_first
            for j, (stop, want) in enumerate(route):
                go = abs(pos[stop] - u); x += z[n][2 * j] * (q * go) ** 0.5; d += go; u = pos[stop]; way += go
                if stop != at: acts += [('收臂', None), ('到站', stop)]
                at, tag, last = stop, sees(u), j == len(route) - 1; watch = (want or check) and tag and d > 0
                if watch: new = z[n][2 * j + 1] * P.TRUE_SEEN_SD; g.see(new - x, d); x, d = new, 0.0; acts += [('收臂', None), ('看标记', tag)]
                if not last and go > 0: back += 1                                        # 中途停靠按一次返回计时，含观测
                elif watch: look += 1
            if check and not ok(g.m, d, s, T): defer += 1; continue                      # 倍数更新以后不再满足
            cut += 1; over += abs(b * s + x) > T; acts.append(('切割', n))
        out.append((look, back, defer, cut, over, way))
        if trace is not None: trace.append((t, k, acts))
    return out


def noise(rng, task):
    """一面墙的随机数，各组、各份计划共用。"""
    return rng.normal(P.TRUE_BIAS, P.TRUE_BIAS_SD), {'精对位': rng.normal(), **{n: rng.normal(0, 1, 2 * STOPS) for n in sorted(task['槽'])}}
