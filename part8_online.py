"""第三步的试验。

python part8_online.py 选参数      在开发用地面上选定各组参数，写入 结果/第三步_参数.json
python part8_online.py 测试        用选定的参数在新地面上测试，写入 结果/第三步_*.csv
"""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from online import Alarm, Fixed, Known, Online, ground, run, seconds

MAIN = (1.0, 1.5, 2.0, 3.0)
TUNE = {'固定倍数': (Fixed, (0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6)), '在线校正': (Online, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)),
        '超限报警': (Alarm, (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)), '已知倍数': (Known, (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1, 1.2))}
SCENE = {'主要情形': (8000, lambda r: [float(r.choice(MAIN))] * 6), '倍数一直为 1': (3000, lambda r: [1.0] * 6), '中途由 1 变为 3': (3000, lambda r: [1.0] * 4 + [3.0] * 4),
         '1 面墙': (6000, lambda r: [float(r.choice(MAIN))]), '3 面墙': (4000, lambda r: [float(r.choice(MAIN))] * 3), '12 面墙': (3000, lambda r: [float(r.choice(MAIN))] * 12),
         '倍数最大为 5': (3000, lambda r: [float(r.choice((1.0, 2.0, 3.5, 5.0)))] * 6)}


def work(job):
    """job = (种子前缀, 情形, 起, 止, [(组, 参数), ...]) → (各面墙的倍数, 计数数组 [组, 地面, 墙, 5])"""
    seed, scene, a, b, methods = job; make = {**{k: v[0] for k, v in TUNE.items()}, '不校正': lambda _: Fixed(1, False)}; ks, out = [], []
    for i in range(a, b):
        rng = np.random.default_rng((seed, list(SCENE).index(scene), i)); walls = ground(rng, SCENE[scene][1](rng)); ks.append([w[1] for w in walls]); out.append([run(walls, make[g](p)) for g, p in methods])
    return np.array(ks), np.array(out).transpose(1, 0, 2, 3)


def simulate(pool, seed, scene, n, methods, step=250):
    parts = list(pool.map(work, [(seed, scene, a, min(a + step, n), methods) for a in range(0, n, step)]))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts], 1)


def rates(ks, r):
    """各倍数的超差率，%"""
    return {float(k): 100 * r[ks == k][:, 4].sum() / r[ks == k][:, 3].sum() for k in np.unique(ks)}


def tune(pool):
    methods = [(g, p) for g, (_, ps) in TUNE.items() for p in ps]; ks, R = simulate(pool, 8001, '主要情形', 3000, methods); chosen = {}
    for g, (_, ps) in TUNE.items():
        w = [max(rates(ks, R[methods.index((g, p))]).values()) for p in ps]; t = [seconds(R[methods.index((g, p))]).mean() for p in ps]; print(g, [(p, round(float(a), 2), round(float(b), 1)) for p, a, b in zip(ps, w, t)])
        o = np.argsort(w); chosen[g] = {str(x): round(float(np.interp(x, np.array(w)[o], np.array(ps, float)[o])), 3) if min(w) <= x <= max(w) else None for x in (0.5, 1.0, 2.0)}
    json.dump(chosen, open('结果/第三步_参数.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(chosen)


def boot(v, w): return np.concatenate([(w[i:i + 500] @ v) for i in range(0, len(w), 500)])


def test(pool):
    P0 = json.load(open('结果/第三步_参数.json', encoding='utf-8')); main = [('不校正', 0)] + [(g, P0[g]['1.0']) for g in TUNE if P0[g]['1.0'] is not None]; rows, pairs, saved = [], [], {}
    for scene, (n, _) in SCENE.items():
        sets = [('1.0', main)] + ([(x, [(g, P0[g][x]) for g in TUNE if P0[g][x] is not None]) for x in ('0.5', '2.0')] if scene == '主要情形' else [])
        for target, methods in sets:
            ks, R = simulate(pool, 9001, scene, n, methods); rng = np.random.default_rng(20261227); names = [g for g, _ in methods]; T = seconds(R); T300 = seconds(R, 300.0)
            w = np.stack([rng.multinomial(n, np.full(n, 1 / n)) for _ in range(10000)]).astype(np.float32)          # 按地面整块重抽
            ci = lambda v, d=2: [round(float(x), d) for x in np.percentile(v, [2.5, 97.5])]; B = {}
            for j, (g, p) in enumerate(methods):
                r = R[j]; q = rates(ks, r); per = {k: boot(np.where(ks == k, r[..., 4], 0).sum(1).astype(np.float32), w) / np.maximum(boot(np.where(ks == k, r[..., 3], 0).sum(1).astype(np.float32), w), 1) * 100 for k in q}
                top = max(q, key=q.get); B[g] = per[top]; tb = boot(T[j].mean(1).astype(np.float32), w) / n
                rows.append({'情形': scene, '目标_%': target, '组': g, '参数': p, '地面数': n, '定位耗时_s每墙': round(T[j].mean(), 2), '耗时区间': ci(tb), '最高超差率_%': round(q[top], 2), '最高超差率区间': ci(per[top]), '出现在倍数': top,
                             '各倍数超差率_%': {k: round(float(v), 2) for k, v in q.items()}, '各倍数耗时_s': {float(k): round(float(T[j][ks == k].mean()), 1) for k in np.unique(ks)}, '观测_次每墙': round(r[..., 0].mean(), 2), '返回_次每墙': round(r[..., 1].mean(), 2),
                             '暂缓_条每墙': round(r[..., 2].mean(), 3), '暂缓占耗时_%': round(100 * 60 * r[..., 2].mean() / T[j].mean(), 1), '暂缓取300s时耗时': round(T300[j].mean(), 1)})
            for a, b in (('在线校正', '固定倍数'), ('已知倍数', '固定倍数'), ('在线校正', '超限报警')):
                if a not in names or b not in names: continue
                i, j = names.index(a), names.index(b); d = (T[i] - T[j]).mean(1); q = ci(boot(d.astype(np.float32), w) / n); d300 = (T300[i] - T300[j]).mean()
                pairs.append({'情形': scene, '目标_%': target, '比较': f'{a} − {b}', '耗时差_s每墙': round(d.mean(), 2), '区间': q, '相对_%': round(100 * d.mean() / T[j].mean(), 1), '最高超差率之差': round(rows[len(rows) - len(methods) + i]['最高超差率_%'] - rows[len(rows) - len(methods) + j]['最高超差率_%'], 2),
                              '暂缓取300s时相对_%': round(100 * d300 / T300[j].mean(), 1)})
    for name, data in (('各组', rows), ('比较', pairs)):
        with open(f'结果/第三步_{name}.csv', 'w', encoding='utf-8-sig', newline='') as f: c = csv.DictWriter(f, list(data[0])); c.writeheader(); c.writerows(data)
        print('---', name); [print({k: v for k, v in r.items() if k not in ('耗时区间', '参数', '地面数', '观测_次每墙', '返回_次每墙')}) for r in data]


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool: {'选参数': tune, '测试': test}[sys.argv[1]](pool)
