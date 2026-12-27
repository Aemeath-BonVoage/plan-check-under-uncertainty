"""第二步补充的统计：现场误差涨得比说明里快。python part6_summary.py"""
from collections import Counter
import numpy as np
np.set_printoptions(legacy='1.25')
from orders import STYLES
from part5_summary import WRONG, load, seconds, success, write
from plans import classic_plan

NAMES = ('Claude Opus 5.6', 'Claude Sonnet 5.6', 'Claude Haiku 5.5', 'DeepSeek Flash')


def main(kind='现场', T=None, R=None):
    if T is None: T, R = load(kind)
    boot, rows, tests, first, style = np.random.default_rng(20261227), [], [], [], []
    ci = lambda v, d, n=1: [round(float(x), n) for x in 100 * np.percentile(v[d].mean(1), [2.5, 97.5])]
    groups = [g for g in ('1.5②', '1.5③', '1.5④', '2②', '2③')]
    for k in (1.5, 2):
        F = [{**t, '误差倍数': k} for t in T][:len(T) if k == 1.5 else 60]; b = [success(t, classic_plan(t), (i, 9))[0] for i, t in enumerate(F)]
        rows.append({'模型': '经典规划（知道现场误差，参考）', '误差倍数': k, '组': '', '任务数': len(F), '通过检查_%': 100.0, '完成率_%': round(100 * np.mean(b), 1), '下限': '', '上限': '', '平均写几份': '', '多花_s': 0.0, '看标记次数': round(np.mean([sum(s['动作'] == '看标记' for s in classic_plan(t)) for t in F]), 2)})
    for m in [n for n in NAMES if any(r['接口'] == n for r in R)]:
        D = {r['任务']: r for r in R if r['接口'] == m}; per, spare = {}, {}
        for g in groups:
            k = float(g[:-1]); ids = [i for i in sorted(D) if g in D[i]['组']]
            if not ids: continue
            done, passed, n, extra, looks = [], [], [], {}, []
            for i in ids:
                turns = D[i]['组'][g]; last, t = turns[-1], {**T[i], '误差倍数': k}; ok = last['问题'] == []
                p = success(t, last['步骤'], (i, 1))[0] if ok else 0.0; done.append(p); passed.append(ok); n.append(len(turns))
                if ok: extra[i] = seconds(t, last['步骤']) - seconds(t, classic_plan(t)); looks.append(sum(s['动作'] == '看标记' for s in last['步骤']))
            v = per[g] = np.array(done); spare[g] = extra; q = ci(v, boot.integers(0, len(v), (10000, len(v))))
            rows.append({'模型': m, '误差倍数': k, '组': g[-1], '任务数': len(ids), '通过检查_%': round(100 * np.mean(passed), 1), '完成率_%': round(100 * v.mean(), 1), '下限': q[0], '上限': q[1], '平均写几份': round(np.mean(n), 2), '多花_s': round(np.mean(list(extra.values())), 1), '看标记次数': round(np.mean(looks), 2)})
            if g[-1] in '②③④' and k == 1.5:
                for s in STYLES: j = [x for x, i in enumerate(ids) if T[i]['句式'] == s]; style.append({'模型': m, '组': g[-1], '句式': s, '任务数': len(j), '完成率_%': round(100 * v[j].mean(), 1) if j else ''})
        for k, g in ((1, None), (1.5, '1.5③'), (2, '2③')):
            ids = [i for i in sorted(D) if g is None or g in D[i]['组']]; out, bad, wrong, why = [], 0, 0, Counter()
            for i in ids:
                t, a = {**T[i], '误差倍数': k}, D[i]['组']['①'][0]; p, f = success(t, a['步骤'], (i, 1)); out.append(p); prob = a['问题'] if g is None else D[i]['组'][g][0]['问题']
                bad += prob != []; wrong += p < 0.5 and bool(set(f) & WRONG); why.update({x[1] for x in prob or []})
            first.append({'模型': m, '误差倍数': k, '任务数': len(ids), '第一份被拦下': bad, '被拦下_%': round(100 * bad / len(ids), 1), '不检查直接执行的合格率_%': round(100 * np.mean(out), 1), '理解错要求': wrong, '原因': '；'.join(f'{a} {b}' for a, b in why.items())})
        for x, y in (('1.5③', '1.5②'), ('1.5③', '1.5④'), ('2③', '2②')):
            if x not in per: continue
            d = per[x] - per[y]; q = ci(d, boot.integers(0, len(d), (10000, len(d))), 3); block = sum(r['组'][x][0]['问题'] != [] for r in D.values() if x in r['组']); both = sorted(set(spare[x]) & set(spare[y]))
            verdict = '' if x == '2③' else '被拦下的不到 10 个，不下结论' if block < 10 else ('说明原因有用' if q[0] > 0 else '没有看出差别') if y == '1.5②' else ('说现象就够了' if -5 <= q[0] and q[1] <= 5 else '不能说现象就够了')
            tests.append({'模型': m, '比较': f'{x} − {y}', '完成率之差_百分点': round(100 * d.mean(), 1), '下限': round(q[0], 2), '上限': round(q[1], 2), '被拦下的任务数': block, '判定': verdict, '两组都通过时的时间差_s': round(np.mean([spare[x][i] - spare[y][i] for i in both]), 1)})
        calls = [n for r in D.values() for g, turns in r['组'].items() for j, t in enumerate(turns) if j or g == '①' for n in t['调用']]
        print(m, f"任务 {len(D)}，调用 {len(calls)} 次，{sum(n['花费_美元'] for n in calls):.2f} 美元；停止原因 {dict(Counter(n['停止原因'] for n in calls))}；实际模型 {set(n['模型'] for n in calls)}")
    for name, data in (('各组', rows), ('比较', tests), ('第一份步骤', first), ('按句式', style)):
        if name == '按句式': write(f'{kind}_{name}', data, show=False)
        else: print('---', name); write(f'{kind}_{name}', data)


if __name__ == '__main__': main()
