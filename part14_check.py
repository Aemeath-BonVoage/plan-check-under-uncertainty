"""第五步的复核：更换随机种子、各组耗时的置信区间，以及执行前剔除规范不允许切的槽。先运行 part13_defer.py。"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from part13_defer import GROUPS, KEEP, MODELS, analyse, chained, ci, cost, ground, load, split, tasks, write

if __name__ == '__main__':
    names, rows = [g[0] for g in GROUPS], []; T, R = tasks('正式'), load('正式'); banned = lambda t, n: t['承重墙'] and t['槽'][n]['方向'] == '横'; out = []
    for r in R:
        t, p = T[r['任务']], r['步骤']
        if split(t, p)[0]: continue
        for s in p:
            if s['动作'] in ('切割', '暂缓') and s['对象'] not in t['要求']: out.append((r['接口'], r['任务'], s['动作'], s['对象'], '规范不允许切' if banned(t, s['对象']) else '其他'))
    print('计划中多出的槽', out)
    with ProcessPoolExecutor(6) as pool:
        S1, S2 = (np.concatenate(list(pool.map(ground, [(seed, x, x + 200) for x in range(0, 8000, 200)])), 1) for seed in (14001, 14002))
        C = cost(S1.sum(2)) / 6; W = np.random.default_rng(3).multinomial(8000, np.full(8000, 1 / 8000), 4000) / 8000; write('耗时区间', [{'组': n, '定位耗时_s每墙': round(float(c.mean()), 2), '区间': ci(W @ c, 2)} for n, c in zip(names, C)])
        rows += [{**p, '数据': '更换随机种子'} for p in analyse('', S2, names, True)[1]]
        m = 'Claude Haiku 5.5'; P = {r['任务']: split(T[r['任务']], r['步骤']) for r in R if r['接口'] == m}; ids = [i for i in sorted(P) if not P[i][0]]; job = ([T[i] for i in ids], [(P[i][0], [n for n in P[i][1] if not banned(T[i], n)], P[i][2], P[i][3]) for i in ids], 15001)
        rows += [{**p, '数据': 'Haiku 5.5，执行前剔除规范不允许切的槽'} for p in analyse('', sum(pool.map(chained, [(*job, x, x + 25) for x in range(0, 300, 25)])), names + [g[0] for g in KEEP], False)[1]]
    write('复核', [r for r in rows if r['比较'] in ('标记，在线校正 − 标记，固定倍数', '边缘，在线校正 − 标记，在线校正', '边缘，在线校正 − 标记，固定倍数')])
