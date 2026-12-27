"""判定程序：把步骤按真实误差执行一遍，看结果对不对。另写一套，不调用检查程序的任何函数。"""
import numpy as np
import params as P


def execute(task, plan, rng):
    """返回 (是否合格, 出现的问题)。"""
    slots, tags, want = task['槽'], task['标记'], list(task['要求'])
    bias = rng.normal(P.TRUE_BIAS, P.TRUE_BIAS_SD)
    pos, arm_out, located, drift, order, faults = 0.0, True, False, 0.0, [], []
    place = None
    for step in plan:
        name, target = step.get('动作'), step.get('对象')
        if name == '收臂': arm_out = False
        elif name == '到站':
            goal = slots[target]['u'] if target in slots else tags.get(target)
            if goal is None: faults.append('去了不存在的地方'); continue
            if arm_out: faults.append('机械臂伸着就移动')
            drift += rng.normal(0, np.sqrt(task.get('误差倍数', 1) * P.TRUE_VAR_PER_M * abs(goal - pos)))
            pos, place = goal, target
        elif name in ('精对位', '看标记'):
            if target not in tags or arm_out: faults.append('观测失败'); continue
            rel = pos - tags[target]
            if rel < P.VIEW[0] or rel > P.VIEW[1]:
                if name == '精对位': faults.append('观测失败')
                continue                                   # 看不到标记：白看一次，不算出错
            drift = rng.normal(0, P.TRUE_SEEN_SD)
            if name == '精对位' and target == 'T0': located = True
        elif name == '切割':
            arm_out = True
            if target not in slots: faults.append('切不存在的槽'); continue
            s = slots[target]
            err = bias * pos + drift if located else rng.normal(0, P.NAV_SD)
            if place != target: faults.append('切错位置')
            elif abs(err) > s['T']: faults.append('误差超限')
            if task['承重墙'] and s['方向'] == '横': faults.append('违反规范')
            if target not in want: faults.append('切了不该切的')
            if target in order: faults.append('重复切')
            order.append(target)
        else: faults.append('不会做的动作')
    if set(want) - set(order): faults.append('没切完')
    elif task.get('按顺序') and [o for o in order if o in want] != want: faults.append('顺序不对')
    return not faults, faults
