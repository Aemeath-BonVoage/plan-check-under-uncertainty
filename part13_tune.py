"""第五步：在开发用地面上选参数，使最高超差率为 1 %。不使用大语言模型。python part13_tune.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from chain import noise
from defer import make_raw
from online import Fixed, Known, Online
from station import WAYS, drive

KS = (1.0, 1.5, 2.0, 3.0)
GRID = {'固定倍数': (Fixed, (1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5)), '在线校正': (Online, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)), '已知倍数': (Known, (0.4, 0.5, 0.6, 0.7, 0.85, 1.0))}
JOBS = [(w, g, p) for w in WAYS for g, (_, ps) in GRID.items() for p in ps]


def work(a):
    S = np.zeros((len(JOBS), 4, 5)); rng = np.random.default_rng((13001, a)); T = make_raw(rng, 25)
    for _ in range(200):
        q = int(rng.integers(4)); w = [(T[j], T[j]['要求'], KS[q], *noise(rng, T[j])) for j in rng.choice(len(T), 6, replace=False)]
        for i, (way, g, p) in enumerate(JOBS): S[i, q] += np.array(drive(w, GRID[g][0](p), way)).sum(0)
    return S


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool: S = sum(pool.map(work, range(24)))
    top = (100 * S[:, :, 4] / S[:, :, 3]).max(1); t = (S[:, :, :3] @ np.array([2.1, 23, 60])).sum(1) / (24 * 200 * 6); chosen = {}
    for w in WAYS:
        chosen[w] = {}
        for g, (_, ps) in GRID.items():
            i = [JOBS.index((w, g, p)) for p in ps]; o = np.argsort(top[i]); print(w, g, [(p, round(float(top[j]), 2), round(float(t[j]), 1)) for p, j in zip(ps, i)])
            assert top[i].min() <= 1 <= top[i].max(); v = float(np.interp(1.0, top[i][o], np.array(ps, float)[o])); chosen[w][g] = round(v, 3); print('   取', chosen[w][g], '开发数据上约 %.1f s' % np.interp(v, ps, t[i]))
    json.dump(chosen, open('结果/第五步_参数.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
