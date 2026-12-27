"""第四步的复核：换一批随机数重新运行 100 次排列，并统计任务中看不到标记的槽。先运行 part10_chain.py。python part12_repeat.py"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import params as P
from part10_chain import MODELS, NAMES, cost, plans, table, work

if __name__ == '__main__':
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for model in MODELS:
            keep, _ = plans(model); S = sum(pool.map(work, [(model, a, a + 10) for a in range(1000, 1100, 10)])); f, o, r, od = (NAMES.index(x) for x in ('固定倍数', '在线校正', '规则计划＋在线校正', '在线校正，可删返回'))
            blind = [not any(P.VIEW[0] <= t['槽'][n]['u'] - v <= P.VIEW[1] for v in t['标记'].values()) for t, *_ in keep for n in t['要求']]; far = np.array([any(not any(P.VIEW[0] <= t['槽'][n]['u'] - v <= P.VIEW[1] for v in t['标记'].values()) for n in t['要求']) for t, *_ in keep])
            top = lambda g: round(float((100 * S[g, :, :, 5].sum(0) / S[g, :, :, 4].sum(0)).max()), 2); rel = lambda a, b, m=slice(None): round(float(100 * (cost(S[a, m].sum((0, 1))) / cost(S[b, m].sum((0, 1))) - 1)), 1)
            rows.append({'模型': model, '任务数': len(keep), '在线−固定_%': rel(o, f), '最高超差率_在线_%': top(o), '最高超差率_固定_%': top(f), '模型计划−规则计划_%': rel(o, r), '可删返回后_%': rel(od, r), '看不到标记的槽_%': round(100 * float(np.mean(blind)), 1), '含有这类槽的任务数': int(far.sum())})
    table('复核', rows)
