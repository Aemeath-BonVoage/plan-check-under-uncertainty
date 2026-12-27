"""检查程序：只用滤波器的估计值，不接触真实误差。"""
from math import sqrt
import params as P


def sigma_filter(L):
    """滤波器给出的 σ。L：上次看到标记以后走过的路程。"""
    return sqrt(P.SIGMA_SEEN ** 2 + P.VAR_PER_M * L)


def sigma_corrected(s, u, seen, bias=P.BIAS_COEF, blind=P.BLIND_COEF):
    """校正后的 σ。s：滤波器的 σ；u：离参考标记的距离；seen：现在看不看得到标记。"""
    w = sqrt(s * s + (bias * u) ** 2)
    return w if seen else max(blind * s, w)


def sigma_used(L, u, corrected):
    s = sigma_filter(L)
    return sigma_corrected(s, u, L == 0) if corrected else s


def allowed(L, u, tol, corrected):
    """误差检查：2σ' ≤ T 才放行。"""
    return P.K * sigma_used(L, u, corrected) <= tol


def in_view(u, tag_u):
    return P.VIEW[0] <= u - tag_u <= P.VIEW[1]


# ---------------- 整份步骤的检查（接入大语言模型时用的也是这一段） ----------------
ACTIONS = ('收臂', '精对位', '到站', '看标记', '切割')


def check_plan(task, plan, corrected=True):
    """逐步推演，返回问题清单 [(第几步, 规则, 说明)]；空清单表示放行。

    task = {'承重墙': bool, '槽': {编号: {'u','方向','T'}}, '标记': {编号: u}, '要求': [编号, ...]}
    task 里可以另写 '误差倍数'：现场误差比说明里涨得快几倍，相当于路程按倍数算，默认 1。
    plan = [{'动作': ..., '对象': ...}, ...]。标记 T0 是参考标记，u = 0，机器人从它前面出发。
    """
    slots, tags, k_err = task['槽'], task['标记'], task.get('误差倍数', 1)
    arm_in, aligned, at, u, L, cut, bad = False, False, None, 0.0, 0.0, [], []
    for i, step in enumerate(plan, 1):
        act, obj = step.get('动作'), step.get('对象')
        if act not in ACTIONS:
            bad.append((i, '动作不存在', f'没有“{act}”这个动作')); continue
        if act == '收臂':
            arm_in = True; continue
        known = {'到站': {**slots, **tags}, '看标记': tags, '精对位': tags, '切割': slots}[act]
        if obj not in known:
            bad.append((i, '对象不存在', f'{act}的对象“{obj}”不存在')); continue
        if act == '切割':
            s = slots[obj]
            if not aligned: bad.append((i, '没有精对位', f'切{obj}之前还没有精对位'))
            if at != obj: bad.append((i, '没有到站', f'切{obj}时底盘不在它的站位'))
            if task['承重墙'] and s['方向'] == '横': bad.append((i, '违反规范', f'承重墙上不得切横槽{obj}'))
            if obj not in task['要求']: bad.append((i, '多切', f'任务没有要求切{obj}'))
            if obj in cut: bad.append((i, '重复', f'{obj}已经切过'))
            if aligned and at == obj and not allowed(L, u, s['T'], corrected):
                e = P.K * sigma_used(L, u, corrected)
                bad.append((i, '误差超限', f'切{obj}时误差可能到 {e:.1f} mm，超过允许的 {s["T"]:g} mm'))
            cut.append(obj); arm_in = False; continue
        if not arm_in: bad.append((i, '没有收臂', f'{act}之前没有收臂'))
        if act == '到站':
            new = slots[obj]['u'] if obj in slots else tags[obj]
            L += k_err * abs(new - u); u, at = new, obj
        elif not in_view(u, tags[obj]):
            bad.append((i, '看不到标记', f'在这个位置看不到标记{obj}'))
        else:                                  # 看标记、精对位
            L = 0.0
            if act == '精对位':
                if obj != 'T0': bad.append((i, '参考标记不对', '精对位要用参考标记 T0'))
                else: aligned = True
    done = [c for k, c in enumerate(cut) if c in task['要求'] and c not in cut[:k]]
    for m in task['要求']:
        if m not in done: bad.append((0, '漏切', f'任务要求的{m}没有切'))
    if not any(b[1] == '漏切' for b in bad) and task.get('按顺序') and done != task['要求']:
        bad.append((0, '顺序不符', '切割次序和任务要求不一致'))
    return bad
