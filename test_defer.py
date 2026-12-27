"""不联网核对第五步的程序。python test_defer.py"""
import numpy as np
import defer, llm, params as P, part13_defer as M
from chain import execute, noise
from checker import check_plan
from defer import make_raw, order_of, split
from judge import execute as judge
from online import Fixed, Known, Online
from orders import describe
from station import WAYS, drive, feasible, rule_plan, seen, spots

T = make_raw(np.random.default_rng(77), 30); S = lambda a, o=None: {'动作': a, '对象': o}; rng = np.random.default_rng(2)
# 1 任务：每条要求至少三条槽；正式任务与试跑任务不重复；能选的观测位置越多，切不了的槽越少
assert len(T) == 180 and all(len(t['要求']) >= 3 and set(t['槽']) | set(t['标记']) <= set(llm.TARGETS) for t in T)
F, G = M.tasks('正式'), M.tasks('试跑'); assert len(F) == 90 and not {describe(t) for t in F} & {describe(t) for t in G}
bad = [100 * np.mean([not feasible(t, n, w) for t in T for n in t['要求']]) for w in WAYS]; assert bad[0] > bad[1] > bad[2] > 0
# 2 每个观测位置都看得到标记；视野边缘离标记不超过视野
for t in T:
    for n in t['要求']:
        for w in WAYS: d, x, name = spots(t, n, w); assert seen(t['标记'], x) and abs(d - abs(x - t['槽'][n]['u'])) < 1e-9 and (w == '边缘' or name)
# 3 规则计划：次序正确，检查程序找不出问题，暂缓的正是切不了的槽
for t in T:
    for w in ('标记', '槽位'):
        p = rule_plan(t, w); body = [s for s in p if s['动作'] != '暂缓']; cut = [s['对象'] for s in body if s['动作'] == '切割']
        assert order_of(p) == t['要求'] and {s['对象'] for s in p if s['动作'] == '暂缓'} == {n for n in t['要求'] if not feasible(t, n, w)} and check_plan({**t, '要求': cut}, body) == [] and split(t, p)[3] == len(t['要求']) - len(cut)
# 4 只到标记处观测时，与第四步的程序逐墙一致（第四步的程序已与第三步核对）
n = 0
for i in range(300):
    r = np.random.default_rng((8, i)); U = [T[j] for j in r.permutation(180)[:6]]; k = float(r.choice((1, 1.5, 2, 3))); N = [noise(r, t) for t in U]
    for m in (Fixed(1.8), Online(0.25), Known(0.5)): x = execute([(t, ('T0', [(s, [[s, False]]) for s in t['要求']]), k, b, z) for t, (b, z) in zip(U, N)], m); y = drive([(t, t['要求'], k, b, z) for t, (b, z) in zip(U, N)], m, '标记'); assert [tuple(map(int, v[:5])) for v in x] == [tuple(map(int, v)) for v in y]; n += 6
# 5 视野边缘：把动作另算一遍真实误差，超差率应当一致；每条槽不是切割就是暂缓
c = o = c2 = o2 = 0
for i in range(2500):
    r = np.random.default_rng((9, i)); U = [T[j] for j in r.permutation(180)[:6]]; tr = []; res = drive([(t, t['要求'], 3.0, *noise(r, t)) for t in U], Fixed(1.0), '边缘', tr); assert all(x[2] + x[3] == len(t['要求']) for x, t in zip(res, U)); c += sum(x[3] for x in res); o += sum(x[4] for x in res)
    for t, k, acts in tr:
        for _ in range(2):
            u, e, b = 0.0, rng.normal(0, P.TRUE_SEEN_SD), rng.normal(P.TRUE_BIAS, P.TRUE_BIAS_SD)
            for a, v in acts:
                if v == '切': c2 += 1; o2 += abs(b * u + e) > t['槽'][a]['T']
                else: e = rng.normal(0, P.TRUE_SEEN_SD) if v else e + rng.normal(0, (k * P.TRUE_VAR_PER_M * abs(a - u)) ** 0.5); u = a
p, q = o / c, o2 / c2; se = (p * (1 - p) / c + q * (1 - q) / c2) ** 0.5; assert abs(p - q) < 3 * se
# 6 应当退回的计划；全部暂缓不退回
t = T[0]; w = t['要求']; f = rule_plan(t, '槽位'); assert split(t, None)[0] and split(t, f[:1] + f[2:])[0] and split(t, f + [S('暂缓', w[0])])[0] and split(t, f + [S('暂缓', 'S9')])[0]; x = split(t, [S('收臂'), S('精对位', 'T0')] + [S('暂缓', n) for n in w]); assert not x[0] and x[3] == len(w)
# 7 保留动作时，动作交给判定程序执行，只可能出现误差超限
for i in range(150):
    r = np.random.default_rng((10, i)); U = [T[j] for j in r.permutation(180)[:6]]; tr = []; execute([(t, split(t, rule_plan(t, '槽位'))[2], 2.0, *noise(r, t)) for t in U], Online(0.26), trace=tr)
    for t, k, acts in tr: assert set(judge({**t, '要求': [x for a, x in acts if a == '切割']}, [S(*a) for a in acts], rng)[1]) <= {'误差超限'}
# 8 提示词只多了暂缓，误差公式没有变
assert '√(0.333 + 11.55 × L)' in defer.SYSTEM and '暂缓' not in llm.SYSTEM and '暂缓' in str(defer.SCHEMA) and '暂缓' not in str(llm.SCHEMA)
print(f'第五步的核对全部通过：与第四步的程序比较 {n} 面墙，一致；边缘观测的超差率 {100 * p:.2f} %，另算 {100 * q:.2f} %；标称误差下切不了的槽（标记、槽位、边缘）{[round(float(x), 1) for x in bad]} %')
