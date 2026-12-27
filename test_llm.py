"""不联网核对第二步的程序：用假的回答代替大语言模型。"""
import json, shutil, tempfile
from collections import Counter
from pathlib import Path
import numpy as np
import llm, part5_llm as M, part5_summary as S
from checker import check_plan, sigma_used
from judge import execute
from orders import STYLES, describe, make_all
from plans import KINDS, classic_plan, spoil

T = M.tasks('正式'); assert len(T) == 60 and Counter(t['句式'] for t in T) == {s: 10 for s in STYLES}
assert not {json.dumps(t, ensure_ascii=False) for t in T} & {json.dumps(t, ensure_ascii=False) for t in M.tasks('试跑')}, '试跑任务混进了正式任务'
assert T == M.tasks('正式'), '任务不能重现'
rng = np.random.default_rng(0)
for t in T:
    p = classic_plan(t); assert M.check(t, p) == [] and len(t['要求']) >= 3 and np.mean([execute(t, p, rng)[0] for _ in range(50)]) > 0.8
    assert set(t['槽']) | set(t['标记']) <= set(llm.TARGETS)
    # 要求理解错了，检查程序查不出，判定程序查得出
    q = spoil(t, p, '顺序颠倒', rng)[1]
    if M.check(t, q) == []: assert not execute(t, q, rng)[0]
# 说明里写的误差公式和检查程序一致，包括放行与否
for i in range(0, 19):
    for j in range(0, 60):
        u, L = 0.12 * i, 0.12 * j; s = (0.333 + 11.55 * L) ** 0.5; w = (s * s + (0.6 * u) ** 2) ** 0.5; E = 2 * w if L == 0 else 2 * max(1.4 * s, w); F = 2 * sigma_used(L, u, True)
        assert abs(E - F) < 0.01 and all((E <= x) == (F <= x) for x in (3, 5, 8))
# 输出格式能表示正确步骤
enc = lambda plan: json.dumps({'steps': [{'action': s['动作'], 'target': s['对象'] or '无'} for s in plan]}, ensure_ascii=False)
assert llm.parse(enc(classic_plan(T[0]))) == classic_plan(T[0]) and llm.parse('{"steps": [') is None


class Fake:
    """假的模型：第一次有一半写错；说明原因就改对，不说明就再错一次；偶尔没有可用的回答。"""
    def __init__(self): self.seen, self.rng = [], np.random.default_rng(1)
    def __call__(self, api, messages):
        text = messages[0]['content']; t = next(x for x in ALL if describe(x) == text); p = classic_plan(t); self.seen.append(messages); turn = len(messages) // 2
        assert [m['role'] for m in messages] == ['user', 'assistant'] * turn + ['user']
        k = ALL.index(t); bad = k % 2 == 0 and not (turn and '没有满足的前提' in messages[-1]['content']) and turn < 2
        if bad: p = spoil(t, p, KINDS[2], self.rng)[1]
        empty = k == 7
        note = {'模型': api['模型'], '停止原因': 'schema_enforcement_failed' if empty else 'end_turn', '输入token': 1500, '输出token': 2000, '回答': enc(p), '花费_美元': 0.001}
        return (None if empty else p), [{'type': 'text', 'text': enc(p)}], note


APIS = {n: {'名称': n, '模型': n, '重复': k, '官方': k == 1} for n, k in (('甲 1', 1), ('乙', 3))}
ALL = M.tasks('试跑'); fake = Fake(); g = M.chain(ALL[0], APIS['甲 1'], fake)
assert [len(g[k]) for k in '①②③'] == [1, 3, 2] and g['②'][-1]['问题'] == [] and g['③'][-1]['问题'] == []
two = [m for m in fake.seen if len(m) == 3]; assert any(m[2]['content'] == M.ASK_AGAIN for m in two) and any('没有满足的前提' in m[2]['content'] and '底盘不在它的站位' in m[2]['content'] for m in two)
assert abs(M.spent(g) - 0.001 * 4) < 1e-12 and len(fake.seen) == 4                   # 第一次回答只算一次钱
assert [len(M.chain(ALL[7], APIS['甲 1'], fake)[k]) for k in '①②③'] == [1, 1, 1]
assert M.check(ALL[0], []) and M.check(ALL[0], [])[0][1] == '没有切割'

# 整条流程：到上限就停，接着跑能补完，网络错误不保存
keep, tmp = (M.OUT, S.load, S.write), Path(tempfile.mkdtemp())
try:
    M.OUT = tmp; assert not M.main(fake, ['试跑', '--上限', '0.005'], APIS); n = len(list((tmp / '试跑').glob('回答_*'))); assert 0 < n < 20
    def broken(*a): raise ConnectionError('断网')
    assert not M.main(broken, ['试跑', '--上限', '9'], APIS) and len(list((tmp / '试跑').glob('回答_*'))) == n
    assert M.main(fake, ['试跑', '--上限', '9'], APIS) and len(list((tmp / '试跑').glob('回答_*'))) == 20
    got = {}; S.load = lambda kind: (json.loads((tmp / kind / '任务.json').read_text(encoding='utf-8')), [json.loads(f.read_text(encoding='utf-8')) for f in sorted((tmp / kind).glob('回答_*'))]); S.write = lambda name, rows: got.update({name: rows})
    S.main('试跑'); r = {(x['模型'], x['组']): x for x in got['试跑_各组']}
    assert r['甲 1', '①']['通过检查_%'] == 40.0 and r['甲 1', '③']['通过检查_%'] == 90.0 and r['甲 1', '①']['没写出来'] == 1 and ('乙（经中转站）', '③') in r
    assert {x['判定'] for x in got['试跑_比较'] if '中转站' in x['模型']} == {'', '经中转站，不下结论'}
finally:
    M.OUT, S.load, S.write = keep; shutil.rmtree(tmp)
    for f in Path('结果').glob('试跑_第一次没通过的原因_*.json'): f.unlink()
print('第二步的程序全部通过（没有联网）')
