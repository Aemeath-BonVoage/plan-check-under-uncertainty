"""第四步的试验：大语言模型的计划接上在线校正。不调用接口。python part10_chain.py"""
import csv, json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from chain import execute, noise, parse, rejected
from online import Fixed, Known, Online
from part5_summary import load
from plans import classic_plan

MODELS = ('Claude Opus 5.6', 'Claude Sonnet 5.6', 'Claude Haiku 5.5', 'DeepSeek Flash')
KINDS, KS, REPS, SEED = ('正式', '现场', '验证'), (1.0, 1.5, 2.0, 3.0), 300, 10001
P0 = {g: v['1.0'] for g, v in json.load(open('结果/第三步_参数.json', encoding='utf-8')).items()}
M = {'固定倍数': Fixed(P0['固定倍数']), '在线校正': Online(P0['在线校正']), '已知倍数': Known(P0['已知倍数'])}
GROUPS = [('原计划', '模型', Fixed(1), False, False)] + [(g, '模型', m, True, False) for g, m in M.items()] + [(g + '，可删返回', '模型', M[g], True, True) for g in ('固定倍数', '在线校正')] \
    + [('规则计划＋' + g, '规则', M[g], True, False) for g in ('固定倍数', '在线校正')]
NAMES = [g[0] for g in GROUPS]


def plans(model):
    """[(任务, 模型计划, 规则计划, 次序是否正确)] 和退回的原因"""
    keep, back = [], Counter()
    for kind in KINDS:
        T, R = load(kind)
        for r in sorted((r for r in R if r['接口'] == model and r['重复'] == 0), key=lambda r: r['任务']):
            t, p = T[r['任务']], r['组']['①'][0]['步骤']; why = rejected(t, p)
            if why: back['、'.join(why)] += 1
            else: keep.append((t, parse(p), parse(classic_plan(t)), [s['对象'] for s in p if s['动作'] == '切割'] == t['要求']))
    return keep, back


def work(job):
    """返回 [组, 任务, 倍数, 9]：墙数、观测、返回、暂缓、切割、超差、完成、路程、超差的墙"""
    model, a, b = job; keep, _ = plans(model); S = np.zeros((len(GROUPS), len(keep), len(KS), 9))
    for i in range(a, b):
        rng = np.random.default_rng((SEED, i)); ids = rng.permutation(len(keep))
        for h in range(0, len(ids) - 5, 6):
            q = int(rng.integers(len(KS))); w = [(j, *noise(rng, keep[j][0])) for j in ids[h:h + 6]]
            for g, (_, src, m, check, trim) in enumerate(GROUPS):
                walls = [(keep[j][0], keep[j][1 if src == '模型' else 2], KS[q], bias, z) for j, bias, z in w]
                for (j, *_), r in zip(w, execute(walls, m, check, trim)):
                    look, back, defer, cut, over, way = r; right = keep[j][3] or src == '规则'
                    S[g, j, q] += (1, look, back, defer, cut, over, right and not defer and not over, way, over > 0)
    return S


def cost(s, rework=0.0): return s[..., 1] * 2.1 + s[..., 2] * 23 + s[..., 3] * 60 + rework * s[..., 5]
def ci(v, n=2): return [round(float(x), n) for x in np.percentile(v, [2.5, 97.5])]


def table(name, rows):
    with open(f'结果/第四步_{name}.csv', 'w', encoding='utf-8-sig', newline='') as f: c = csv.DictWriter(f, list(rows[0])); c.writeheader(); c.writerows(rows)
    print('---', name); [print(r) for r in rows]


def main():
    rows, pairs = [], []
    with ProcessPoolExecutor(6) as pool:
        for model in MODELS:
            keep, sent = plans(model); n = len(keep); S = sum(pool.map(work, [(model, a, a + 25) for a in range(0, REPS, 25)]))
            boot = np.random.default_rng(20261227); W = boot.multinomial(n, np.full(n, 1 / n), 10000).astype(float)      # 按任务重抽样
            A = S.sum(2); tot = A.sum(1); walls = W @ A[0, :, 0]; T = {}; top = {}
            for g, name in enumerate(NAMES):
                rate = 100 * S[g, :, :, 5].sum(0) / S[g, :, :, 4].sum(0); k = int(rate.argmax()); top[name] = float(rate[k]); T[name] = cost(A[g])
                rows.append({'模型': model, '任务数': n, '组': name, '定位耗时_s每墙': round(cost(tot[g]) / tot[g, 0], 2), '耗时区间': ci(W @ T[name] / walls), '最高超差率_%': round(top[name], 2), '最高超差率区间': ci(100 * (W @ S[g, :, k, 5]) / (W @ S[g, :, k, 4])), '出现在倍数': KS[k],
                             '各倍数超差率_%': [round(float(x), 2) for x in rate], '平均超差率_%': round(100 * tot[g, 5] / tot[g, 4], 2), '计入返工_s每墙': round(cost(tot[g], 120.0) / tot[g, 0], 2), '观测_次每墙': round(tot[g, 1] / tot[g, 0], 2), '返回_次每墙': round(tot[g, 2] / tot[g, 0], 2),
                             '暂缓_条每墙': round(tot[g, 3] / tot[g, 0], 3), '完成率_%': round(100 * tot[g, 6] / tot[g, 0], 1), '各倍数完成率_%': [round(100 * float(x), 1) for x in S[g, :, :, 6].sum(0) / S[g, :, :, 0].sum(0)], '路程_m每墙': round(tot[g, 7] / tot[g, 0], 2)})
            for a, b in (('在线校正', '固定倍数'), ('在线校正，可删返回', '固定倍数，可删返回'), ('规则计划＋在线校正', '规则计划＋固定倍数'), ('在线校正', '规则计划＋在线校正'), ('在线校正，可删返回', '规则计划＋在线校正')):
                d, base = T[a] - T[b], T[b]; diff = d.sum() / tot[0, 0]; rel = 100 * d.sum() / base.sum(); q, qr = ci(W @ d / walls), ci(100 * (W @ d) / (W @ base), 1); full = [cost(tot[NAMES.index(x)], 120.0) for x in (a, b)]; verdict = ''
                if (a, b) == ('在线校正', '固定倍数'):
                    one = top[a] <= 1.2 and top[a] <= top[b] + 0.2; two = q[1] < 0 and rel <= -5; verdict = '有效' if one and two else f"超差率{'符合' if one else '不符合'}，耗时{'符合' if two else '相当' if abs(rel) < 5 else '不符合'}"
                if (a, b) == ('在线校正', '规则计划＋在线校正'): verdict = '相当' if -5 < qr[0] and qr[1] < 5 else '不相当'
                pairs.append({'模型': model, '比较': f'{a} − {b}', '耗时差_s每墙': round(diff, 2), '区间': q, '相对_%': round(rel, 1), '相对区间': qr, '最高超差率之差': round(top[a] - top[b], 2), '计入返工相对_%': round(100 * (full[0] / full[1] - 1), 1), '判定': verdict})
            print(model, '参加执行', n, '份；退回', dict(sent), '；次序不符', sum(not x[3] for x in keep), flush=True)
    table('各组', rows); table('比较', pairs)


if __name__ == '__main__': main()
