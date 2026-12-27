"""不联网核对第二步补充的程序：用假的回答代替大语言模型。"""
import json
from collections import Counter
import numpy as np
import params as P, part5_llm as M, part6_summary as S
from judge import execute
from orders import STYLES, describe
from plans import classic_plan

T = M.tasks('现场'); key = lambda t: json.dumps(t, ensure_ascii=False)
assert len(T) == 120 and Counter(t['句式'] for t in T) == {s: 20 for s in STYLES} and T == M.tasks('现场')
assert not {key(t) for t in T} & ({key(t) for t in M.tasks('正式')} | {key(t) for t in M.tasks('试跑')})
rng, need = np.random.default_rng(0), {1.5: 0, 2: 0}
for t in T:
    p = classic_plan(t); assert M.check(t, p) == [] and '误差倍数' not in t
    for k in (1.5, 2):
        f = {**t, '误差倍数': k}; q = classic_plan(f); need[k] += M.check(f, p) != []; assert M.check(f, q) == [] and M.check(t, q) == [] and describe(f) == describe(t), '模型不应看到误差倍数'
print('说明里的正确步骤，现场被拦下的份数', need)
# 倍数的含义：检查时 σ² 的增长乘 k，和直接改参数一致；真实误差的方差也乘 k
old = P.VAR_PER_M
for t in T[:60]:
    p = classic_plan(t); a = M.check({**t, '误差倍数': 1.5}, p); P.VAR_PER_M = old * 1.5; b = M.check(t, p); P.VAR_PER_M = old; assert a == b
far = {'承重墙': False, '槽': {'S1': {'u': 1.0, '方向': '竖', 'T': 5.0}}, '标记': {'T0': 0.0}, '要求': ['S1'], '按顺序': True}; go = [{'动作': a, '对象': o} for a, o in (('收臂', None), ('精对位', 'T0'), ('到站', 'S1'), ('切割', 'S1'))]
from math import erf, sqrt
for k in (1, 2):
    s = sqrt(P.TRUE_SEEN_SD ** 2 + k * P.TRUE_VAR_PER_M + P.TRUE_BIAS_SD ** 2); c = lambda x: 0.5 * (1 + erf(x / s / sqrt(2))); th = c(5 - P.TRUE_BIAS) - c(-5 - P.TRUE_BIAS)
    assert abs(np.mean([execute({**far, '误差倍数': k}, go, rng)[0] for _ in range(20000)]) - th) < 0.015


class Fake:
    """第一次按说明写；② 不知道为什么，照抄；③④ 按现场误差改对。"""
    def __init__(self): self.log = []
    def __call__(self, api, messages):
        t = next(x for x in T if describe(x) == messages[0]['content']); say = messages[-1]['content']; self.log.append(say); p = classic_plan(t)
        if '没有满足的前提' in say or '应改为' in say: p = classic_plan({**t, '误差倍数': 2 if self.two else 1.5})
        return p, 'x', {'模型': api['模型'], '停止原因': 'end_turn', '输入token': 1, '输出token': 1, 'token数是估计的': False, '回答': '', '花费_美元': 0.001}


R = []
for i, t in enumerate(T):
    f = Fake(); f.two = True; g = M.chain(t, {'模型': '假'}, f, {k: v for k, v in M.FIELD.items() if k == 1.5 or i < 60}); R.append({'接口': 'Claude Haiku 5.5', '官方': True, '任务': i, '重复': 0, '组': g})
    assert set(g) == {'①', '1.5②', '1.5③', '1.5④'} | ({'2②', '2③'} if i < 60 else set()); hit = g['1.5②'][0]['问题'] != []
    assert [len(g[x]) for x in ('1.5②', '1.5③', '1.5④')] == ([3, 2, 2] if hit else [1, 1, 1]) and abs(M.spent(g) - 0.001 * len(f.log)) < 1e-9
    if hit: assert any('17.325' in s and '第' not in s for s in f.log) and any('误差可能到' in s for s in f.log) and M.ASK_AGAIN in f.log
got = {}; S.write = lambda name, rows, show=True: got.update({name: rows}); S.main('现场', T, R)
r = {(x['模型'], x['误差倍数'], x['组']): x for x in got['现场_各组']}; h = need[1.5] / 120 * 100
assert abs(r['Claude Haiku 5.5', 1.5, '②']['通过检查_%'] - (100 - h)) < 0.1 and r['Claude Haiku 5.5', 1.5, '③']['通过检查_%'] == 100 and [x['判定'] for x in got['现场_比较']] == ['说明原因有用', '说现象就够了', '']
assert got['现场_第一份步骤'][0]['第一份被拦下'] == 0 and got['现场_第一份步骤'][1]['第一份被拦下'] == need[1.5]
# 验证用的任务是全新的；统计程序：② 照抄说明就一直不过，③ 改对
import part7_confirm as C
V = M.tasks('验证'); assert len(V) == 120 and not {key(t) for t in V} & ({key(t) for t in T} | {key(t) for t in M.tasks('正式')} | {key(t) for t in M.tasks('试跑')})
old, T[:] = list(T), V; R = []
for i, t in enumerate(V): f = Fake(); f.two = True; R.append({'接口': 'Claude Haiku 5.5', '任务': i, '组': M.chain(t, {'模型': '假'}, f, {2: '②③'})}); assert set(R[-1]['组']) == {'①', '2②', '2③'}
C.write = lambda *a, **k: None; x = C.main('验证', V, R)[0]; assert x['验证一'] == '得到验证' and x['③最后通过_%'] == 100 and x['②最后通过_%'] == 0 and x['第一份被拦下'] == sum(M.check({**t, '误差倍数': 2}, classic_plan(t)) != [] for t in V)
print('第二步补充的程序全部通过（没有联网）')
