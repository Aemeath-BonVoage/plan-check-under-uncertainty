"""第二步的任务：随机墙面 + 一句中文施工要求。要求按句式生成，所以正确的切割次序已知。"""
import params as P
from plans import classic_plan

STYLES = ('报编号', '说方位', '排除', '按规范', '改口', '先后条件')


def _wall(rng):
    tags, u = {'T0': 0.0}, 0.0
    while u < 2.0: u = round(u + float(rng.choice(P.GAPS)), 2); tags[f'T{len(tags)}'] = u
    n = int(rng.integers(5, 7)); spots = rng.choice(range(1, P.N_STATION + 1), n, replace=False)     # 编号打乱，不按位置排
    return tags, {f'S{k + 1}': {'u': round(P.STEP * int(i), 2), '方向': '横' if rng.random() < 0.4 else '竖', 'T': float(rng.choice(P.TOLS))} for k, i in enumerate(spots)}


def _sentence(style, slots, rng):
    """返回 (施工要求, 正确次序)；这面墙不适合这种句式时返回 None。"""
    left = sorted(slots, key=lambda k: slots[k]['u']); upright = [k for k in left if slots[k]['方向'] == '竖']; way = int(rng.integers(2))
    pick = [str(x) for x in rng.permutation(list(slots))]; a, b, c, d = pick[:4]
    if style == '报编号': n = int(rng.integers(3, 5)); return f"按 {'、'.join(pick[:n])} 的次序切。", pick[:n]
    if style == '说方位':
        if way: return '先切最右边的一条，再从左到右切其余的。', [left[-1]] + left[:-1]
        return ('从右到左把竖槽都切了，横槽这次不切。', upright[::-1]) if 3 <= len(upright) < len(slots) else None
    if style == '排除':
        return (f'除了 {a} 以外都切，从左到右。', [k for k in left if k != a]) if way else (f'除了 {a} 和 {b} 以外都切，从右到左。', [k for k in left[::-1] if k not in (a, b)])
    if style == '按规范':
        if not 3 <= len(upright) < len(slots): return None
        return ('规范允许切的槽都切，从右到左。', upright[::-1]) if way else ('规范允许切的槽都切，从左到右。', upright)
    if style == '改口':
        if way: return f'先切 {a}，再切 {b}，最后切 {c}。等一下，{c} 提到最前面，另外两条先后不变。', [c, a, b]
        return f'依次切 {a}、{b}、{c}。{b} 先不切了，换成 {d}，次序不变。', [a, d, c]
    return f'{a}、{b}、{c}、{d} 都要切。{b} 必须在 {a} 之前切，{d} 放最后，{c} 第一个切。', [c, b, a, d]


def make(style, rng):
    while True:
        tags, slots = _wall(rng); s = _sentence(style, slots, rng)
        if not s: continue
        text, want = s; flat = any(slots[k]['方向'] == '横' for k in want)
        bearing = style == '按规范' or (not flat and rng.random() < 0.5)          # 别的句式不要求切不合规的槽
        task = {'承重墙': bearing, '槽': slots, '标记': tags, '要求': want, '按顺序': True, '句式': style, '施工要求': text}
        if len(want) >= 3 and classic_plan(task): return task


def make_all(rng, each):
    return [make(s, rng) for _ in range(each) for s in STYLES]


def describe(task):
    """给模型看的墙面信息和施工要求。"""
    tag = '，'.join(f'{k} 在 {u:g} m' for k, u in task['标记'].items())
    slot = '\n'.join(f"- {k}：位置 {s['u']:g} m，{s['方向']}槽，允许误差 {s['T']:g} mm" for k, s in task['槽'].items())
    return f"墙面：{'承重墙' if task['承重墙'] else '非承重墙'}\n标记：{tag}\n槽：\n{slot}\n\n施工要求：{task['施工要求']}"
