"""第三步的补充统计与复核：平均超差率、计入返工的耗时、换随机种子、倍数估计的收敛过程。先运行 part8_online.py。"""
import csv, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from online import RATIO, Online, ground, run, seconds
from part8_online import TUNE, rates, simulate


def save(name, rows):
    with open(f'结果/第三步_{name}.csv', 'w', encoding='utf-8-sig', newline='') as f: c = csv.DictWriter(f, list(rows[0])); c.writeheader(); c.writerows(rows)


def track(job):
    """各面墙结束时，倍数的后验中位数与真值之比"""
    k, a, b = job; out = []
    for i in range(a, b):
        rng = np.random.default_rng((9003, int(k * 10), i)); keep = []

        class Watch(Online):
            def start(self, _): return self
        g = Watch(0.5)
        for w in ground(rng, [k] * 12): run([w], g); keep.append(g.m / (k * RATIO))
        out.append(keep)
    return out


if __name__ == '__main__':
    P0 = json.load(open('结果/第三步_参数.json', encoding='utf-8')); M = [('不校正', 0)] + [(g, P0[g]['1.0']) for g in TUNE]; total, by = [], []
    with ProcessPoolExecutor(6) as pool:
        for seed, label in ((9001, '正式'), (9002, '换种子')):
            ks, R = simulate(pool, seed, '主要情形', 8000, M)
            for (g, _), r in zip(M, R):
                total.append({'运行': label, '组': g, '定位耗时_s每墙': round(seconds(r).mean(), 2), '计入返工_s每墙': round((seconds(r) + 120 * r[..., 4]).mean(), 2), '最高超差率_%': round(max(rates(ks, r).values()), 2), '平均超差率_%': round(100 * r[..., 4].sum() / r[..., 3].sum(), 2)})
                if label != '正式': continue
                rng = np.random.default_rng(7)
                for k in (1.0, 1.5, 2.0, 3.0):
                    x = r[ks[:, 0] == k].sum(1); w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), 4000); q = np.percentile(100 * (w @ x[:, 4]) / (w @ x[:, 3]), [2.5, 97.5])
                    by.append({'组': g, '倍数': k, '地面数': len(x), '超差率_%': round(100 * x[:, 4].sum() / x[:, 3].sum(), 2), '下限': round(q[0], 2), '上限': round(q[1], 2)})
        conv = []
        for k in (1.0, 3.0):
            v = np.array(sum(pool.map(track, [(k, a, a + 100) for a in range(0, 1000, 100)]), []))
            for j in range(12): conv.append({'倍数': k, '墙数': j + 1, '中位数': round(float(np.median(v[:, j])), 3), '第10百分位': round(float(np.percentile(v[:, j], 10)), 3), '第90百分位': round(float(np.percentile(v[:, j], 90)), 3)})
    for n, d in (('复核', total), ('各倍数超差率', by), ('倍数估计', conv)): save(n, d); print('---', n); [print(*r.values()) for r in d]
