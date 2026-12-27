"""随机任务、经典规划写出的正确步骤，以及六类人为改错。"""
import copy
import params as P
from checker import allowed, in_view, check_plan


def random_task(rng):
    """3～5 条槽，标记间距随机，要求其中 2～4 条按指定次序切。"""
    tags, u = {'T0': 0.0}, 0.0
    while u < 2.0: u += float(rng.choice(P.GAPS)); tags[f'T{len(tags)}'] = u
    n = int(rng.integers(3, 6)); bearing = bool(rng.random() < 0.4)
    us = sorted(rng.choice(range(1, 19), n, replace=False))
    slots = {f'S{k + 1}': {'u': round(P.STEP * int(i), 2), '方向': '横' if rng.random() < 0.4 else '竖', 'T': float(rng.choice(P.TOLS))} for k, i in enumerate(us)}
    legal = [k for k, s in slots.items() if not (bearing and s['方向'] == '横')]
    if len(legal) < 2: return random_task(rng)
    want = [str(x) for x in rng.permutation(legal)[:int(rng.integers(2, len(legal) + 1))]]
    return {'承重墙': bearing, '槽': slots, '标记': tags, '要求': want, '按顺序': True}


def classic_plan(task, corrected=True):
    """经典规划：按次序切，误差检查不通过就先看标记，看不到就先去标记那里。切不了返回 None。"""
    S = lambda a, o=None: {'动作': a, '对象': o}
    plan, u, L, k_err = [S('收臂'), S('精对位', 'T0')], 0.0, 0.0, task.get('误差倍数', 1)
    for k in task['要求']:
        s = task['槽'][k]; near = min(task['标记'], key=lambda t: abs(task['标记'][t] - s['u'])); tu = task['标记'][near]
        if plan[-1]['动作'] == '切割': plan.append(S('收臂'))
        if allowed(L + k_err * abs(s['u'] - u), s['u'], s['T'], corrected): L += k_err * abs(s['u'] - u); plan.append(S('到站', k))
        elif in_view(s['u'], tu): L = 0.0; plan += [S('到站', k), S('看标记', near)]
        else: L = k_err * abs(s['u'] - tu); plan += [S('到站', near), S('看标记', near), S('到站', k)]
        if not allowed(L, s['u'], s['T'], corrected): return None
        u = s['u']; plan.append(S('切割', k))
    return plan


KINDS = ('漏掉动作', '动作写错', '没有先到站', '对象不存在', '违反规范', '顺序颠倒')


def spoil(task, plan, kind, rng):
    """把正确步骤改错一处。返回 (任务, 步骤)；这个任务改不出这类错误时返回 None。"""
    task, plan = copy.deepcopy(task), copy.deepcopy(plan)
    pick = lambda f: (lambda c: int(rng.choice(c)) if c else None)([i for i, s in enumerate(plan) if f(s)])
    if kind == '漏掉动作': i = pick(lambda s: s['动作'] in ('收臂', '精对位', '看标记')); del plan[i]
    elif kind == '动作写错':
        i = pick(lambda s: s['动作'] in ('到站', '看标记')); plan[i]['动作'] = {'到站': '切割', '看标记': '到站'}[plan[i]['动作']]
    elif kind == '没有先到站': i = pick(lambda s: s['动作'] == '到站' and s['对象'] in task['槽']); del plan[i]
    elif kind == '对象不存在': i = pick(lambda s: s['对象'] is not None); plan[i]['对象'] = plan[i]['对象'][0] + '9'
    elif kind == '违反规范':
        i = pick(lambda s: s['动作'] == '切割'); task['承重墙'] = True; task['槽'][plan[i]['对象']]['方向'] = '横'
    else:
        c = [i for i, s in enumerate(plan) if s['动作'] == '切割']; a, b = c[0], c[1]; x, y = plan[a]['对象'], plan[b]['对象']
        for s in plan: s['对象'] = {x: y, y: x}.get(s['对象'], s['对象'])
    return task, plan
