"""第二步的统计。python part5_summary.py [试跑|正式]"""
import csv, gzip, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
np.set_printoptions(legacy='1.25')
import params as P
from judge import execute
from orders import STYLES
from plans import classic_plan

WRONG = {'没切完', '切了不该切的', '顺序不对', '重复切'}           # 要求理解错了
N_RUN, SPEED = 200, 0.10


def success(task, plan, key):
    """按真实误差执行 200 遍的合格率，以及出现过的问题。"""
    if plan is None: return 0.0, Counter({'没有写出来': N_RUN})
    rng, faults, good = np.random.default_rng([77, *key]), Counter(), 0
    for _ in range(N_RUN):
        ok, f = execute(task, plan, rng); good += ok; faults.update(set(f))
    return good / N_RUN, faults


def seconds(task, plan):
    """看标记和移动的时间。"""
    u, t = 0.0, 0.0
    for s in plan:
        if s['动作'] == '看标记': t += P.T_LOOK
        if s['动作'] == '到站': v = {**{k: x['u'] for k, x in task['槽'].items()}, **task['标记']}.get(s['对象'], u); t += abs(v - u) / SPEED; u = v
    return t


def load(kind):
    """读任务和回答。没有原始文件夹时，读合并压缩后的“原始回答_….jsonl.gz”。"""
    folder, packed = Path('结果/第二步') / kind, Path(f'结果/原始回答_{kind}.jsonl.gz')
    if folder.exists(): return json.loads((folder / '任务.json').read_text(encoding='utf-8')), [json.loads(f.read_text(encoding='utf-8')) for f in sorted(folder.glob('回答_*.json'))]
    lines = [json.loads(x) for x in gzip.decompress(packed.read_bytes()).decode('utf-8').splitlines()]; return lines[0], lines[1:]


def pack(kind):
    text = '\n'.join(json.dumps(x, ensure_ascii=False, separators=(',', ':')) for x in [*(lambda a: [a[0], *a[1]])(load(kind))])
    Path(f'结果/原始回答_{kind}.jsonl.gz').write_bytes(gzip.compress(text.encode('utf-8'), 9, mtime=0))


def write(name, rows, show=True):
    with open(f'结果/{name}.csv', 'w', encoding='utf-8-sig', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows if show else []: print(r)


def main(kind):
    T, R = load(kind); boot = np.random.default_rng(20261227); rows, tests, why, style = [], [], [], []
    base = [classic_plan(t) for t in T]; b = [success(t, p, (i, 9))[0] for i, (t, p) in enumerate(zip(T, base))]
    rows.append({'模型': '经典规划（参考）', '组': '', '通过检查_%': 100.0, '执行合格率_%': round(100 * np.mean(b), 1), '下限': '', '上限': '', '平均写几份': '', '比经典规划多花_s': 0.0, '没写出来': 0})
    for m in dict.fromkeys(r['接口'] for r in R):
        D = [r for r in R if r['接口'] == m]; ids = sorted({r['任务'] for r in D}); per = {}; real = D[0]['官方']; m += '' if real else '（经中转站）'
        draw = boot.integers(0, len(ids), (10000, len(ids)))
        for g in '①②③':
            by, ok, extra, lost, n, miss = {i: [] for i in ids}, [], [], 0, [], Counter()
            for r in D:
                last, t = r['组'][g][-1], T[r['任务']]; p, faults = success(t, last['步骤'], (r['任务'], 1)); by[r['任务']].append(p); passed = last['问题'] == []; ok.append(passed); n.append(len(r['组'][g])); lost += last['步骤'] is None
                if passed: extra.append(seconds(t, last['步骤']) - seconds(t, base[r['任务']]))
                if passed and p < 0.5: miss['理解错要求' if set(faults) & WRONG else '其他'] += 1
            v = per[g] = np.array([np.mean(by[i]) for i in ids]); q = 100 * np.percentile(v[draw].mean(1), [2.5, 97.5])
            rows.append({'模型': m, '组': g, '通过检查_%': round(100 * np.mean(ok), 1), '执行合格率_%': round(100 * v.mean(), 1), '下限': round(q[0], 1), '上限': round(q[1], 1), '平均写几份': round(np.mean(n), 2), '比经典规划多花_s': round(np.mean(extra), 1) if extra else '', '没写出来': lost})
            why.append({'模型': m, '组': g, '情况': '通过检查但执行不合格（份）', '理解错要求': miss['理解错要求'], '其他': miss['其他']})
            for s in STYLES: k = [j for j, i in enumerate(ids) if T[i]['句式'] == s]; style.append({'模型': m, '组': g, '句式': s, '任务数': len(k), '执行合格率_%': round(100 * v[k].mean(), 1) if k else ''})
        fail = {r['任务'] for r in D if r['组']['①'][0]['问题'] != []}
        for x, y in (('③', '②'), ('②', '①'), ('③', '①')):
            d = per[x] - per[y]; q = 100 * np.percentile(d[draw].mean(1), [2.5, 97.5])
            tests.append({'模型': m, '比较': f'{x} − {y}', '合格率之差_百分点': round(100 * d.mean(), 1), '下限': round(q[0], 1), '上限': round(q[1], 1), '第一次没通过的任务数': len(fail),
                          '判定': '' if (x, y) != ('③', '②') else '经中转站，不下结论' if not real else '样本不够，不下结论' if len(fail) < 10 else '告诉原因有用' if q[0] > 0 else '没有看出差别'})
        c = Counter(k for r in D for k in {b[1] for b in r['组']['①'][0]['问题'] or []}); print(m, '第一次没通过的原因（份）', dict(c))
        with open(f'结果/{kind}_第一次没通过的原因_{m.replace(' ', '-')}.json', 'w', encoding='utf-8') as f: json.dump(c, f, ensure_ascii=False)
        calls = [n for r in D for g, turns in r['组'].items() for k, t in enumerate(turns) if k or g == '①' for n in t['调用']]
        print(m, f"调用 {len(calls)} 次，输入 {sum(n['输入token'] for n in calls)}，输出 {sum(n['输出token'] for n in calls)} token，{sum(n['花费_美元'] for n in calls):.3f} 美元；停止原因 {dict(Counter(n['停止原因'] for n in calls))}；实际模型 {set(n['模型'] for n in calls)}")
    for name, data in (('各组', rows), ('比较', tests), ('漏过的错', why), ('按句式', style)): print('---', name); write(f'{kind}_{name}', data)


if __name__ == '__main__': main((sys.argv[1:] or ['正式'])[0])
