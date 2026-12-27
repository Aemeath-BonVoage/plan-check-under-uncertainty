"""第二步：大语言模型写步骤，检查程序把关。

python part5_llm.py 试跑              10 个任务，不计入正式结果
python part5_llm.py 正式 --上限 8      60 个任务；花费到上限（美元）就停，再运行一次会接着做
python part5_llm.py 现场 --上限 8      120 个任务，现场误差涨得比说明里快，见 判据_第二步补充.md
python part5_llm.py 验证 --上限 8      另外 120 个任务，验证现场部分的两个发现
加上 --接口 "DeepSeek Flash" 只跑一个；不写就跑“接口密钥.ini”里填了密钥的全部接口。
"""
import argparse, datetime, json, re, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import llm
from checker import check_plan
from orders import STYLES, describe, make, make_all
from plans import classic_plan

FIELD = {1.5: '②③④', 2: '②③'}                             # 现场误差涨快几倍：比较哪几组；2 倍只用前 60 个任务
REWRITE, OUT = 2, Path('结果/第二步')
ASK_AGAIN = '这份步骤没有通过检查，请重新写一份完整的步骤。'


def tasks(kind):
    if kind in ('现场', '验证'): return field_tasks(7 if kind == '现场' else 8)
    return make_all(np.random.default_rng([20261227, 5]), 10) if kind == '正式' else make_all(np.random.default_rng([20261227, 6]), 2)[:10]


def field_tasks(seed, each=20):
    rng, out = np.random.default_rng([20261227, seed]), []
    for _ in range(each):
        for s in STYLES:
            t = make(s, rng)
            while not all(classic_plan({**t, '误差倍数': k}) for k in FIELD): t = make(s, rng)
            out.append(t)
    return out


def check(task, plan):
    """只查前提、规范和误差。施工要求理解得对不对，检查程序不知道，所以这里不查漏切、多切和次序。"""
    cut = list(dict.fromkeys(s['对象'] for s in plan if s['动作'] == '切割' and s['对象'] in task['槽']))
    bad = check_plan({**task, '要求': cut, '按顺序': False}, plan)
    return bad if cut else bad + [(0, '没有切割', '步骤里没有切割任何一条槽')]


def feedback(bad, reason):
    if not reason: return ASK_AGAIN
    return ASK_AGAIN + '没有满足的前提：\n' + '\n'.join(f'- 第 {i} 步：{why}' if i else f'- {why}' for i, _, why in bad)


def new_formula(k):
    return f'这份步骤没有通过检查。现场测得误差涨得比说明里快，规则 7 里的 s 应改为 √(0.333 + {11.55 * k:g} × L)，其余不变。请重新写一份完整的步骤。'


def chain(task, api, ask, field=None):
    """一个任务的各组，都从同一份第一次回答开始。field 为空：现场和说明一致，组名 ②③；否则组名前面加误差倍数，如 1.5③。"""
    def once(messages):
        notes = []
        for _ in range(2):                                    # 没有可用的回答就重发一次
            plan, content, note = ask(api, messages); notes.append(note)
            if plan is not None: break
        return plan, content, notes

    def record(plan, notes, t=task):
        return {'步骤': plan, '问题': check(t, plan) if plan is not None else None, '调用': notes}

    start = [{'role': 'user', 'content': describe(task)}]
    plan, content, notes = once(start); first = record(plan, notes); groups = {'①': [first]}
    for k, name in [(k, g) for k, gs in (field or {1: '②③'}).items() for g in gs]:
        t = {**task, '误差倍数': k}; turns, msgs, c = [record(plan, notes, t)], start, content
        while turns[-1]['问题'] and len(turns) <= REWRITE:     # 问题为空：通过；为 None：没有可用的回答，停下
            say = new_formula(k) if name == '④' else feedback(turns[-1]['问题'], name == '③')
            msgs = msgs + [{'role': 'assistant', 'content': c}, {'role': 'user', 'content': say}]
            p, c, n = once(msgs); turns.append(record(p, n, t))
        groups[f'{k:g}{name}' if field else name] = turns
    return groups


def spent(groups):
    return sum(n['花费_美元'] for name, turns in groups.items() for k, t in enumerate(turns) if k or name == '①' for n in t['调用'])


def main(ask=llm.ask, argv=None, apis=None):
    a = argparse.ArgumentParser(); a.add_argument('kind', choices=('试跑', '正式', '现场', '验证')); a.add_argument('--上限', type=float, default=1.0); a.add_argument('--并行', type=int, default=4); a.add_argument('--接口', nargs='*'); a = a.parse_args(argv)
    apis = apis or llm.load(); use = a.接口 or list(apis); miss = [n for n in use if n not in apis]
    if miss or not use: raise SystemExit(f'没有填密钥的接口：{miss}' if miss else '还没有填任何密钥')
    T, folder, lock = tasks(a.kind), OUT / a.kind, threading.Lock(); folder.mkdir(parents=True, exist_ok=True)
    (folder / '任务.json').write_text(json.dumps(T, ensure_ascii=False, indent=1), encoding='utf-8')
    jobs = [(m, i, r) for m in use for i in range(len(T)) for r in range(apis[m]['重复'] if a.kind == '正式' else 1)]
    path = lambda m, i, r: folder / f"回答_{re.sub(r'[^\w.]+', '-', m)}_{i:02d}_{r}.json"
    total = [sum(json.loads(path(*j).read_text(encoding='utf-8'))['花费_美元'] for j in jobs if path(*j).exists())]; failed = []

    def work(j):
        m, i, r = j
        if path(*j).exists() or total[0] >= a.上限 or len(failed) >= 3: return
        field = {k: g for k, g in FIELD.items() if k == 1.5 or i < 60} if a.kind == '现场' else {2: '②③'} if a.kind == '验证' else None
        try: g = chain(T[i], apis[m], ask, field)
        except Exception as e:                                 # 网络、限流、登录问题：不保存，下次重跑
            with lock: failed.append(f'{m} 任务 {i}：{type(e).__name__} {str(e)[:200]}')
            return
        with lock:
            total[0] += spent(g); path(*j).write_text(json.dumps({'接口': m, '官方': apis[m]['官方'], '任务': i, '重复': r, '时间': datetime.datetime.now().isoformat(timespec='seconds'), '花费_美元': round(spent(g), 6), '组': g}, ensure_ascii=False, indent=1), encoding='utf-8')
            print(f"{m} 任务 {i} 第 {r + 1} 次：各组写了 {[len(t) for t in g.values()]} 份，累计 {total[0]:.3f} 美元", flush=True)

    with ThreadPoolExecutor(a.并行) as pool: list(pool.map(work, jobs))
    done = sum(path(*j).exists() for j in jobs); print(f'完成 {done}/{len(jobs)}，累计 {total[0]:.3f} 美元（上限 {a.上限:g}）')
    for f in failed: print('没有完成：', f)
    return done == len(jobs)


if __name__ == '__main__': raise SystemExit(0 if main() else 1)
