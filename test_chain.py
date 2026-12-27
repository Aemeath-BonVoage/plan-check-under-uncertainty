"""第四步的核对。用另外生成的任务，不使用大语言模型的计划，不涉及试验结果。python test_chain.py"""
import numpy as np
import params as P
from chain import execute, noise, parse, rejected
from judge import execute as judge
from online import Fixed, Known, Online, run
from orders import make_all
from plans import classic_plan

rng = np.random.default_rng(3); tasks = make_all(np.random.default_rng(99), 40); S = lambda a, o=None: {'动作': a, '对象': o}
# 1 计划的拆分
p = [S('收臂'), S('精对位', 'T0'), S('到站', 'T1'), S('看标记', 'T1'), S('到站', 'S1'), S('切割', 'S1'), S('收臂'), S('看标记', 'T1'), S('到站', 'S2'), S('切割', 'S2')]
assert parse(p) == ('T0', [('S1', [['T1', True], ['S1', False]]), ('S2', [['S1', True], ['S2', False]])])
assert parse([S('收臂'), S('到站', 'S1'), S('精对位', 'T0'), S('切割', 'S1')]) == ('S1', [('S1', [['S1', False]])])
# 2 规则计划、允许删去返回时，与第三步的程序逐墙一致（同一批随机数）
bad = n = 0
for i in range(400):
    r = np.random.default_rng((4, i)); T = [tasks[j] for j in r.permutation(len(tasks))[:6]]; k = float(r.choice((1, 1.5, 2, 3))); N = [noise(r, t) for t in T]
    a = [(t, parse(classic_plan(t)), k, b, z) for t, (b, z) in zip(T, N)]
    o = [(t, k, b, np.array([[z[m][0], z[m][1], z[m][2]] for m in t['要求']] + [[z['精对位'], 0, 0]])) for t, (b, z) in zip(T, N)]
    for m in (Fixed(1.843), Online(0.29), Known(0.557)): x, y = execute(a, m, trim=True), run(o, m); bad += sum(tuple(map(int, u[:5])) != tuple(map(int, v)) for u, v in zip(x, y)); n += 6
print(f'与第三步的程序比较：{n} 面墙，不一致 {bad}'); assert not bad
# 3 计划里多余的返回：保留时多计时，删去时不计
t = next(t for t in tasks if P.VIEW[0] <= t['槽'][t['要求'][0]]['u'] <= P.VIEW[1] and t['槽'][t['要求'][0]]['T'] == 8); s0 = t['要求'][0]
q = [S('收臂'), S('精对位', 'T0'), S('到站', 'T1'), S('看标记', 'T1'), S('到站', s0), S('看标记', 'T0'), S('切割', s0)]; b, z = noise(rng, t)
assert not rejected(t, q); keep, drop = (execute([(t, parse(q), 1.0, b, z)], Fixed(1.843), trim=x)[0] for x in (False, True)); assert keep[1] == 1 and drop[1] == 0 and keep[3] == drop[3] == 1
# 4 应当退回的计划
assert rejected(t, [S('收臂'), S('精对位', 'T1')] + q[2:]) and rejected(t, q[:4] + q[6:]) and rejected(t, None) and rejected(t, q[:2])
# 5 把动作交给另写的判定程序执行，超差率应当一致
for name, m, check in (('按计划执行', Fixed(1), False), ('在线校正', Online(0.29), True)):
    c = o = c2 = o2 = 0
    for i in range(1500):
        r = np.random.default_rng((5, i)); T = [tasks[j] for j in r.permutation(len(tasks))[:6]]; tr = []; w = [(t, parse(classic_plan(t)), 3.0, *noise(r, t)) for t in T]
        res = execute(w, m, check, trace=tr); c += sum(x[3] for x in res); o += sum(x[4] for x in res)
        if check: continue                       # 在线校正的动作取决于已出现的误差，不能换随机数重算，下面只查动作是否合规
        for t, k, acts in tr:
            done = [x for a, x in acts if a == '切割']
            for _ in range(2): f = judge({**t, '要求': done, '误差倍数': k}, [S(*a) for a in acts], rng)[1]; assert set(f) <= {'误差超限'}, f; o2 += f.count('误差超限'); c2 += len(done)
    for t, k, acts in tr: assert set(judge({**t, '要求': [x for a, x in acts if a == '切割']}, [S(*a) for a in acts], rng)[1]) <= {'误差超限'}
    if not check: a, b = o / c, o2 / c2; se = (a * (1 - a) / c + b * (1 - b) / c2) ** 0.5; print(f'{name}：本程序超差率 {100 * a:.2f} %，判定程序 {100 * b:.2f} %，相差 {abs(a - b) / se:.1f} 倍标准误'); assert abs(a - b) < 3 * se
print('第四步的核对全部通过')
