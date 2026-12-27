"""第四步的原因分析，看到结果以后增加，不改变判定。比较四类任务上固定倍数与在线校正的耗时构成。python part11_reason.py"""
import csv, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import params as P
from online import Fixed, Online, ok, run
from orders import STYLES, _sentence, _wall, make
from part5_llm import FIELD
from plans import classic_plan, random_task

P0 = {g: v['1.0'] for g, v in json.load(open('结果/第三步_参数.json', encoding='utf-8')).items()}; KS = (1.0, 1.5, 2.0, 3.0)


def order_task(rng, need):
    """第二步的任务。need：这些倍数下须有可行计划；空：不筛选。正式部分只要求 1，现场和验证部分另要求 1.5 和 2。"""
    s = STYLES[int(rng.integers(6))]
    while need:
        t = make(s, rng)
        if all(classic_plan({**t, '误差倍数': k}) for k in need): return t
    while True:
        tags, slots = _wall(rng); x = _sentence(s, slots, rng)
        if x and len(x[1]) >= 3: return {'承重墙': False, '槽': slots, '标记': tags, '要求': x[1], '按顺序': True}


KIND = {'第三步的任务': random_task, '第二步的任务，现场和验证部分的筛选': lambda r: order_task(r, tuple(FIELD)),
        '第二步的任务，正式部分的筛选': lambda r: order_task(r, (1,)), '第二步的任务，不筛选': lambda r: order_task(r, ())}


def work(job):
    kind, a, b = job; out = np.zeros((2, 5)); info = np.zeros(4); per = []
    for i in range(a, b):
        rng = np.random.default_rng((11001, list(KIND).index(kind), i)); k = float(rng.choice(KS)); walls = []
        for _ in range(6):
            t = KIND[kind](rng); walls.append((t, k, rng.normal(P.TRUE_BIAS, P.TRUE_BIAS_SD), rng.normal(0, 1, (len(t['要求']) + 1, 3))))
            for n in t['要求']:
                s, T = t['槽'][n]['u'], t['槽'][n]['T']; near = min(abs(v - s) for v in t['标记'].values()); vis = any(P.VIEW[0] <= s - v <= P.VIEW[1] for v in t['标记'].values())
                info += (1, not vis, not ok(P0['固定倍数'], 0 if vis else near, s, T), not vis and T == 3)
        r = [np.array(run(walls, m)).sum(0) for m in (Fixed(P0['固定倍数']), Online(P0['在线校正']))]; out += r; per.append([(x[:3] * (2.1, 23, 60)).sum() / 6 for x in r])
    return out, info, per


if __name__ == '__main__':
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for kind in KIND:
            n = 2400; res = list(pool.map(work, [(kind, a, a + 100) for a in range(0, n, 100)])); R = sum(x[0] for x in res) / (6 * n); f = sum(x[1] for x in res); per = np.array(sum((x[2] for x in res), [])); d = per[:, 1] - per[:, 0]
            boot = np.random.default_rng(1).integers(0, n, (4000, n)); q = np.percentile(100 * d[boot].mean(1) / per[:, 0][boot].mean(1), [2.5, 97.5])
            for g, r, t in zip(('固定倍数', '在线校正'), R, per.mean(0)):
                rows.append({'任务': kind, '组': g, '定位耗时_s每墙': round(float(t), 2), '观测_s': round(float(2.1 * r[0]), 2), '返回_s': round(float(23 * r[1]), 2), '暂缓_s': round(float(60 * r[2]), 2), '超差率_%': round(float(100 * r[4] / r[3]), 2), '看不到标记的槽_%': round(float(100 * f[1] / f[0]), 1), '固定倍数下无法切割的槽_%': round(float(100 * f[2] / f[0]), 1),
                             '在线−固定_%': round(float(100 * d.mean() / per[:, 0].mean()), 1) if g == '在线校正' else '', '区间': [round(float(x), 1) for x in q] if g == '在线校正' else ''})
                print(rows[-1], flush=True)
    with open('结果/第四步_原因.csv', 'w', encoding='utf-8-sig', newline='') as h: c = csv.DictWriter(h, list(rows[0])); c.writeheader(); c.writerows(rows)
