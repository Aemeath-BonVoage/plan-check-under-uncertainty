"""验证：全新的 120 个任务，误差增长 2 倍，② 和 ③。python part7_confirm.py"""
import numpy as np
np.set_printoptions(legacy='1.25')
from part5_summary import load, seconds, success, write
from plans import classic_plan

NAMES = ('Claude Opus 5.6', 'Claude Sonnet 5.6', 'Claude Haiku 5.5')
count = lambda p, a: sum(s['动作'] == a for s in p)


def main(kind='验证', T=None, R=None):
    if T is None: T, R = load(kind)
    boot, rows = np.random.default_rng(20261227), []; F = [{**t, '误差倍数': 2} for t in T]
    print('经典规划（知道现场误差）完成率 %.1f %%' % (100 * np.mean([success(t, classic_plan(t), (i, 9))[0] for i, t in enumerate(F)])))
    ci = lambda v: [round(float(x), 1) for x in 100 * np.percentile(v[boot.integers(0, len(v), (10000, len(v)))].mean(1), [2.5, 97.5])]
    for m in [n for n in NAMES if any(r['接口'] == n for r in R)]:
        D = {r['任务']: r['组'] for r in R if r['接口'] == m}; ids = sorted(D); block = [i for i in ids if D[i]['2②'][0]['问题'] != []]; row = {'模型': m, '任务数': len(ids), '第一份被拦下': len(block)}; done, every = {}, {}
        for g in '②③':
            last = {i: D[i]['2' + g][-1] for i in ids}; done[g] = np.array([success(F[i], last[i]['步骤'], (i, 1))[0] if last[i]['问题'] == [] else 0.0 for i in ids])
            every[g] = np.array([float(last[i]['步骤'] is not None and count(last[i]['步骤'], '看标记') >= count(last[i]['步骤'], '切割')) for i in block])
            ok = [i for i in block if last[i]['问题'] == []]
            row |= {f'{g}完成率_%': round(100 * done[g].mean(), 1), f'{g}改一次就通过_%': round(100 * np.mean([len(D[i]['2' + g]) == 2 and last[i]['问题'] == [] for i in block]), 1), f'{g}最后通过_%': round(100 * len(ok) / len(block), 1),
                    f'{g}每刀都看_%': round(100 * every[g].mean(), 1), f'{g}多花_s': round(np.mean([seconds(F[i], last[i]['步骤']) - seconds(F[i], classic_plan(F[i])) for i in ok]), 1)}
        a, b = done['③'] - done['②'], every['②'] - every['③']; qa, qb = ci(a), ci(b)
        row |= {'完成率 ③−②': round(100 * a.mean(), 1), '完成率区间': qa, '每刀都看 ②−③': round(100 * b.mean(), 1), '每刀都看区间': qb,
                '验证一': ('得到验证' if qa[0] > 0 else '没有得到验证') if 'Haiku' in m else '', '验证二': ('得到验证' if qb[0] > 0 else '没有得到验证') if 'Haiku' not in m else ''}
        own = np.random.default_rng(7)                       # 各组自己的区间，另用随机数，不影响上面的结果
        for g in '②③': row[f'{g}区间'] = [round(float(x), 1) for x in 100 * np.percentile(done[g][own.integers(0, len(ids), (10000, len(ids)))].mean(1), [2.5, 97.5])]
        rows.append(row); print(row)
    write(f'{kind}_结果', rows, show=False); return rows


if __name__ == '__main__': main()
