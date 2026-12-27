"""敏感性分析：三个假设值（暂缓时间、返工时间、允许误差的取法）改了以后，结论变不变。每种 8 个训练种子。"""
import csv, time
from multiprocessing import Pool
import numpy as np
np.set_printoptions(legacy="1.25")
import params as P, policies
from policies import QLearning, optimal, threshold
from wall import Truth, Wall

GRID = [round(0.3 + 0.05 * k, 2) for k in range(15)]
CASES = [('基准', {}, P.TOLS)] + [(f'暂缓 {v} s', {'T_DEFER': v}, P.TOLS) for v in (30.0, 120.0, 300.0)] + [(f'返工 {v} s', {'T_REWORK': v}, P.TOLS) for v in (60.0, 300.0, 600.0)] \
    + [('T 只取 3 mm', {}, (3.0,)), ('T 取 5、8 mm', {}, (5.0, 8.0)), ('T 只取 5 mm', {}, (5.0,))]


def setup(change):
    P.T_DEFER, P.T_REWORK = 60.0, 120.0
    for k, v in change.items(): setattr(P, k, v)
    policies.COST = (0.0, P.T_LOOK, P.T_RETURN, P.T_DEFER)


def walls(key, n, tols):
    rng = np.random.default_rng(key); return [Wall(rng, tols) for _ in range(n)]


def score(ws, act, tols):
    """[额外时间, 超差次数, 切的站数] 的平均"""
    rng, out = np.random.default_rng([3, 0]), np.zeros(3)
    for w in ws:
        a = act(w); e = Truth(rng).run(w, a); out += sum(policies.COST[x] for x in a), sum(x != 3 and abs(y) > t for x, y, t in zip(a, e, w.tol)), sum(x != 3 for x in a)
    return out / len(ws)


def job(a):
    k, kind, seed = a; name, change, tols = CASES[k]; setup(change); test = walls([2, 0], 2000, tols)
    if kind == '阈值':
        out, tune = [], walls([4, 0], 2000, tols)
        for c in (False, True):
            lam = min(GRID, key=lambda l: sum(sum(policies.COST[x] for x in threshold(w, c, l)) for w in tune))
            out += [score(test, lambda w: threshold(w, c, lam), tols), score(test, lambda w: optimal(w, c), tols)]
        return k, kind, seed, out
    arg = {'原始': dict(corrected=False), '校正': dict(corrected=True), '不检查': dict(shield=False, train_error='真实')}[kind]
    return k, kind, seed, score(test, QLearning(100 + seed, **arg).train(walls([5, seed], 40000, tols)).act, tols)


if __name__ == '__main__':
    t0, res = time.time(), {}
    jobs = [(k, '阈值', 0) for k in range(len(CASES))] + [(k, q, s) for k, c in enumerate(CASES) for q in ('原始', '校正', '不检查') if not (c[0].startswith('返工') and q != '不检查') for s in range(8)]
    with Pool(14) as pool:
        for k, kind, s, v in pool.imap_unordered(job, jobs): res.setdefault((k, kind), []).append(v)
    rows = []
    for k, (name, change, _) in enumerate(CASES):
        base = 0 if name.startswith('返工') else k            # 返工时间不影响带检查的做法，直接用基准的结果
        th, rew, r = res[(k, '阈值')][0], change.get('T_REWORK', 120.0), {'情形': name}
        for j, tag in enumerate(('原始', '校正')):
            q = np.array(res[(base, tag)]); t, o = th[2 * j], th[2 * j + 1]; d = q[:, 0] - t[0]
            r |= {f'{tag}：阈值_s': round(t[0], 1), f'{tag}：Q_s': round(q[:, 0].mean(), 1), f'{tag}：相对_%': round(100 * d.mean() / t[0], 1), f'{tag}：最优_s': round(o[0], 1),
                  f'{tag}：Q 含返工_s': round(q[:, 0].mean() + rew * q[:, 1].mean(), 1)}
        f = np.array(res[(k, '不检查')]); r |= {'不检查：含返工_s': round(f[:, 0].mean() + rew * f[:, 1].mean(), 1), '不检查：超差率_%': round(100 * f[:, 1].mean() / f[:, 2].mean(), 2)}
        rows.append(r); print(r)
    with open('结果/敏感性分析.csv', 'w', encoding='utf-8-sig', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{time.time() - t0:.0f} s')
