"""第五步的试验：任务不筛选，允许暂缓；比较观测位置和误差校正，并接上大语言模型的计划。

python part13_defer.py 试跑 --上限 0.5     6 个任务，不计入正式结果
python part13_defer.py 正式 --上限 4.6     90 个任务，调用接口；到上限就停，再运行会接着做
python part13_defer.py 地面                不联网、不使用大语言模型：8000 块新地面，次序由规则给出
python part13_defer.py 串联                不联网：执行大语言模型的计划
"""
import argparse, csv, gzip, json, re, sys, threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
import defer, llm
from chain import execute, noise
from defer import make_raw, order_of, split
from online import Fixed, Known, Online
from orders import describe
from station import WAYS, drive, feasible, rule_plan

MODELS = ('Claude Opus 5.6', 'Claude Sonnet 5.6', 'Claude Haiku 5.5', 'DeepSeek Flash')
OUT, PACK, KS = Path('结果/第五步'), Path('结果/原始回答_第五步.jsonl.gz'), (1.0, 1.5, 2.0, 3.0)
KIND = {'固定倍数': Fixed, '在线校正': Online, '已知倍数': Known}
P0 = json.load(open('结果/第五步_参数.json', encoding='utf-8')) if Path('结果/第五步_参数.json').exists() else {}
GROUPS = [(f'{w}，{g}', w, KIND[g](P0[w][g]), 1.0) for w in P0 for g in KIND] + [(f'边缘，{g}，边缘误差 2 倍', '边缘', KIND[g](P0['边缘'][g]), 2.0) for g in ('固定倍数', '在线校正') if P0]
KEEP = [(f'保留动作，{g}', '槽位', KIND[g](P0['槽位'][g]), 0.0) for g in ('固定倍数', '在线校正') if P0]          # 按计划的动作执行，只增加不删除
PAIRS = [(f'{w}，在线校正', f'{w}，固定倍数') for w in WAYS] + [('槽位，在线校正', '标记，在线校正'), ('边缘，在线校正', '标记，在线校正'), ('边缘，固定倍数', '标记，固定倍数'), ('边缘，在线校正', '标记，固定倍数'), ('边缘，在线校正，边缘误差 2 倍', '标记，在线校正')]
JUDGE = {('标记，在线校正', '标记，固定倍数'): '判定一', ('边缘，在线校正', '标记，在线校正'): '判定二'}


# ---------------- 调用接口 ----------------
def tasks(kind): return make_raw(np.random.default_rng([20261227, 9]), 15) if kind == '正式' else make_raw(np.random.default_rng([20261227, 10]), 1)
def path(kind, m, i): return OUT / kind / f"回答_{re.sub(r'[^\w.]+', '-', m)}_{i:03d}.json"


def call(kind, cap, ask=llm.ask, apis=None):
    llm.SYSTEM, llm.SCHEMA = defer.SYSTEM, defer.SCHEMA; apis = apis or llm.load(); T = tasks(kind); (OUT / kind).mkdir(parents=True, exist_ok=True); lock = threading.Lock(); failed = []
    jobs = [(m, i) for i in range(len(T)) for m in MODELS if m in apis]; total = [sum(json.loads(path(kind, *j).read_text(encoding='utf-8'))['花费_美元'] for j in jobs if path(kind, *j).exists())]

    def one(j):
        m, i = j; notes = []
        if path(kind, *j).exists() or total[0] >= cap or len(failed) >= 3: return
        try:
            for _ in range(2):                                  # 没有可用的回答就重发一次
                plan, _, note = ask(apis[m], [{'role': 'user', 'content': describe(T[i])}]); notes.append(note)
                if plan is not None: break
        except Exception as e:
            with lock: failed.append(f'{m} 任务 {i}：{type(e).__name__} {str(e)[:200]}')
            return
        c = sum(n['花费_美元'] for n in notes)
        with lock: total[0] += c; path(kind, *j).write_text(json.dumps({'接口': m, '官方': apis[m]['官方'], '任务': i, '花费_美元': round(c, 6), '步骤': plan, '调用': notes}, ensure_ascii=False, indent=1), encoding='utf-8')
    with ThreadPoolExecutor(12) as pool: list(pool.map(one, jobs))
    print(f'完成 {sum(path(kind, *j).exists() for j in jobs)}/{len(jobs)}，累计 {total[0]:.3f} 美元（上限 {cap:g}）'); [print('没有完成：', f) for f in failed]


def load(kind):
    folder = OUT / kind
    if folder.exists(): return [json.loads(f.read_text(encoding='utf-8')) for f in sorted(folder.glob('回答_*.json'))]
    return [json.loads(x) for x in gzip.decompress(PACK.read_bytes()).decode('utf-8').splitlines()]


def quality(T, R):
    """计划本身的质量，按标称误差增长计算，不涉及执行。"""
    rows = []
    for m in MODELS:
        c, why, spent = Counter(), Counter(), 0.0
        for x in (x for x in R if x['接口'] == m):
            t, p = T[x['任务']], x['步骤']; w = split(t, p)[0]; c['份数'] += 1; spent += x['花费_美元']
            if w: why['、'.join(w)] += 1; continue
            put, cut = ({s['对象'] for s in p if s['动作'] == a} for a in ('暂缓', '切割')); tag, slot = ({n for n in t['要求'] if feasible(t, n, way)} for way in ('标记', '槽位'))
            c['次序不符'] += order_of(p) != t['要求']; c['要求的槽'] += len(t['要求']); c['计划切割'] += len(cut); c['规则（标记）切割'] += len(tag); c['规则（槽位）切割'] += len(slot)
            c['仅在其他槽位观测才能切'] += len(slot - tag); c['其中计划切割'] += len((slot - tag) & cut); c['多余暂缓'] += len(put & slot); c['超差仍切'] += len(cut - slot)
        rows.append({'模型': m, **c, '退回': sum(why.values()), '退回原因': dict(why), '花费_美元': round(spent, 3)})
    return rows


# ---------------- 仿真与统计 ----------------
def cost(s, rework=0.0): return s[..., 1] * 2.1 + s[..., 2] * 23 + s[..., 3] * 60 + rework * s[..., 5]
def ci(v, n=1): return [round(float(x), n) for x in np.percentile(v, [2.5, 97.5])]


def ground(job):
    """返回 [组, 地面, 倍数, 6]：墙数、观测、返回、暂缓、切割、超差"""
    seed, a, b = job; S = np.zeros((len(GROUPS), b - a, 4, 6))
    for i in range(a, b):
        rng = np.random.default_rng((seed, i)); q = int(rng.integers(4)); T = [make_raw(rng, 1)[int(rng.integers(6))] for _ in range(6)]; w = [(t, t['要求'], KS[q], *noise(rng, t)) for t in T]
        for g, (_, way, m, edge) in enumerate(GROUPS): S[g, i - a, q] = (6, *np.array(drive(w, m, way, edge=edge)).sum(0))
    return S


def chained(job):
    """大语言模型的计划。返回 [组, 任务, 倍数, 6]"""
    T, W, seed, a, b = job; S = np.zeros((len(GROUPS) + len(KEEP), len(T), 4, 6))
    for i in range(a, b):
        rng = np.random.default_rng((seed, i)); ids = rng.permutation(len(T))
        for h in range(0, len(ids) - 5, 6):
            q = int(rng.integers(4)); w = [(j, *noise(rng, T[j])) for j in ids[h:h + 6]]
            for g, (_, way, m, edge) in enumerate(GROUPS + KEEP):
                r = drive([(T[j], W[j][1], KS[q], b_, z) for j, b_, z in w], m, way, edge=edge) if edge else execute([(T[j], W[j][2], KS[q], b_, z) for j, b_, z in w], m)
                for (j, *_), x in zip(w, r): S[g, j, q] += (1, x[0], x[1], x[2] + (0 if edge else W[j][3]), x[3], x[4])
    return S


def analyse(label, S, names, absolute, n_boot=10000):
    """S：[组, 单元, 倍数, 6]，按单元重抽样。absolute：是否要求最高超差率不高于 1.2 %。"""
    n, rows, pairs, top = S.shape[1], [], [], {}; boot = np.random.default_rng(20261227); A = S.sum(2); tot = A.sum(1); W = boot.multinomial(n, np.full(n, 1 / n), n_boot).astype(np.float32); C = cost(A).astype(np.float32); B = {}
    for g, name in enumerate(names):
        rate = 100 * S[g, :, :, 5].sum(0) / S[g, :, :, 4].sum(0); k = int(rate.argmax()); top[name] = float(rate[k]); B[name] = W @ C[g]
        rows.append({'数据': label, '组': name, '定位耗时_s每墙': round(cost(tot[g]) / tot[g, 0], 2), '最高超差率_%': round(top[name], 2), '最高超差率区间': ci(100 * (W @ S[g, :, k, 5].astype(np.float32)) / (W @ S[g, :, k, 4].astype(np.float32)), 2), '各倍数超差率_%': [round(float(x), 2) for x in rate], '平均超差率_%': round(100 * tot[g, 5] / tot[g, 4], 2),
                     '计入返工_s每墙': round(cost(tot[g], 120.0) / tot[g, 0], 2), '观测_次每墙': round(tot[g, 1] / tot[g, 0], 2), '返回_次每墙': round(tot[g, 2] / tot[g, 0], 2), '暂缓_条每墙': round(tot[g, 3] / tot[g, 0], 3), '切割_条每墙': round(tot[g, 4] / tot[g, 0], 2)})
    for a, b in PAIRS + ([('保留动作，在线校正', '保留动作，固定倍数'), ('保留动作，在线校正', '槽位，在线校正')] if '保留动作，在线校正' in names else []):
        i, j = names.index(a), names.index(b); rel = 100 * (C[i].sum() / C[j].sum() - 1); q = ci(100 * (B[a] / B[b] - 1)); verdict = ''
        if (a, b) in JUDGE: verdict = JUDGE[a, b] + '：' + ('超差率不符合' if top[a] > top[b] + 0.2 or (absolute and top[a] > 1.2) else '有效' if q[1] < 0 and rel <= -5 else '相当' if abs(rel) < 5 else '不符合')
        pairs.append({'数据': label, '比较': f'{a} − {b}', '相对_%': round(float(rel), 1), '区间': q, '最高超差率之差': round(top[a] - top[b], 2), '计入返工相对_%': round(100 * (cost(tot[i], 120.0) / cost(tot[j], 120.0) - 1), 1), '判定': verdict})
    return rows, pairs


def write(name, rows):
    with open(f'结果/第五步_{name}.csv', 'w', encoding='utf-8-sig', newline='') as f: c = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r))); c.writeheader(); c.writerows(rows)
    print('---', name); [print(r) for r in rows]


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('kind', choices=('试跑', '正式', '地面', '串联', '复核')); a.add_argument('--上限', type=float, default=0.5); a = a.parse_args()
    if a.kind in ('试跑', '正式'): sys.exit(call(a.kind, a.上限))
    rows, pairs, names = [], [], [g[0] for g in GROUPS]
    with ProcessPoolExecutor(6) as pool:
        if a.kind in ('地面', '复核'): seed = 14001 if a.kind == '地面' else 14002; rows, pairs = analyse('规则次序', np.concatenate(list(pool.map(ground, [(seed, x, x + 200) for x in range(0, 8000, 200)])), 1), names, True)
        else:
            T, R = tasks('正式'), load('正式'); write('计划质量', quality(T, R)); PACK.write_bytes(gzip.compress('\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in R).encode('utf-8'), 9, mtime=0))
            for m in MODELS:
                P = {r['任务']: split(T[r['任务']], r['步骤']) for r in R if r['接口'] == m}; ids = [i for i in sorted(P) if not P[i][0]]; job = ([T[i] for i in ids], [P[i] for i in ids], 15001)
                r, p = analyse(m, sum(pool.map(chained, [(*job, x, x + 25) for x in range(0, 300, 25)])), names + [g[0] for g in KEEP], False); rows += r; pairs += p
    write(f'{a.kind}_各组', rows); write(f'{a.kind}_比较', pairs)
