"""第五步：任务不筛选，允许把满足不了误差要求的槽写成“暂缓”。任务、提示词与计划的拆分。"""
import llm
from chain import parse, rejected
from orders import STYLES, _sentence, _wall

SYSTEM = llm.SYSTEM
for a, b in (('写出从开工到切完最后一条槽的全部步骤', '写出从开工到处理完最后一条槽的全部步骤'), ('- 切割：切一条槽。对象写槽的编号。\n', '- 切割：切一条槽。对象写槽的编号。\n- 暂缓：这条槽这次不切，留给人工处理，底盘不用移动。对象写槽的编号。\n'),
             ('6. 只切施工要求里要切的槽，每条切一次，按要求的次序切。', '6. 只处理施工要求里要切的槽，每条要么切割一次，要么暂缓一次，按要求的次序处理。'),
             ('E = 2 × max(1.4 × s, w)。\n', 'E = 2 × max(1.4 × s, w)。\n8. 一条槽只有在先看过离它最近的标记、误差范围仍然超过允许误差时，才能暂缓。能切的槽不得暂缓。\n')):
    assert SYSTEM.count(a) == 1, a; SYSTEM = SYSTEM.replace(a, b)
SCHEMA = {**llm.SCHEMA, 'properties': {'steps': {'type': 'array', 'items': {**llm.SCHEMA['properties']['steps']['items'], 'properties': {'action': {'type': 'string', 'enum': ['收臂', '精对位', '到站', '看标记', '切割', '暂缓']}, 'target': {'type': 'string', 'enum': llm.TARGETS}}}}}}


def make_raw(rng, each):
    """六种句式各 each 个。与第二步的生成方法相同，只是不再要求存在可行计划。"""
    out = []
    for _ in range(each):
        for style in STYLES:
            while True:
                tags, slots = _wall(rng); s = _sentence(style, slots, rng)
                if s and len(s[1]) >= 3: break
            flat = any(slots[k]['方向'] == '横' for k in s[1]); bearing = style == '按规范' or (not flat and rng.random() < 0.5)
            out.append({'承重墙': bearing, '槽': slots, '标记': tags, '要求': s[1], '按顺序': True, '句式': style, '施工要求': s[0]})
    return out


def order_of(plan): return [s['对象'] for s in plan if s['动作'] in ('切割', '暂缓')]


def split(task, plan):
    """返回 (退回的原因, 次序, 保留全部动作的计划, 计划中暂缓的槽数)。"""
    if plan is None: return ['没有计划'], None, None, 0
    put = [s['对象'] for s in plan if s['动作'] == '暂缓']; cut = [s['对象'] for s in plan if s['动作'] == '切割']; body = [s for s in plan if s['动作'] != '暂缓']
    why = [] if put and not cut else rejected(task, body)
    if any(n not in task['槽'] for n in put): why = why + ['暂缓的对象不存在']
    if len(set(put + cut)) < len(put + cut): why = why + ['重复处理']
    if why: return why, None, None, 0
    align, legs = parse(body) if cut else ('T0', [])
    return [], order_of(plan), (align or 'T0', legs), len(put)
