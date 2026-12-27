"""第二部分：何时重新看标记。python part2_rl.py [训练种子数] [训练墙面数] [测试墙面数]"""
import csv, sys, time
from multiprocessing import Pool
import numpy as np
np.set_printoptions(legacy="1.25")
import params as P
from checker import sigma_used
from policies import COST, QLearning, after, always_look, optimal, threshold
from wall import Truth, Wall

GRID = [round(0.3 + 0.05 * k, 2) for k in range(15)]
LEARN = {'Q-learning，原始 σ 检查': dict(shield=True, corrected=False), 'Q-learning，校正 σ 检查': dict(shield=True, corrected=True),
         '不检查，按滤波器 σ 训练': dict(shield=False, train_error='滤波器'), '不检查，按真实误差训练': dict(shield=False, train_error='真实')}


def walls(key, n):
    rng = np.random.default_rng(key); return [Wall(rng) for _ in range(n)]


def score(wall, truth, acts, corrected):
    """一面墙的 [额外时间, 切的站数, 超差站数, 刚好放行的站数, 其中超差的, 看标记次数, 返回次数, 暂缓次数]"""
    e, L, out = truth.run(wall, acts), 0.0, np.zeros(8)
    for i, a in enumerate(acts):
        L = after(wall, i, a, L + P.STEP); out[0] += COST[a]
        if a: out[4 + a] += 1
        if a != 3:
            bad = abs(e[i]) > wall.tol[i]; near = 0.8 * wall.tol[i] <= P.K * sigma_used(L, wall.u[i], corrected) <= wall.tol[i]
            out[1] += 1; out[2] += bad; out[3] += near; out[4] += bad and near
    return out


def job(a):
    name, seed, n_train, n_test = a
    agent = QLearning(seed, **LEARN[name]).train(walls([1, seed], n_train))
    test, rng = walls([2, 0], n_test), np.random.default_rng([3, 0])
    return name, seed, np.array([score(w, Truth(rng), agent.act(w), '校正' in name) for w in test])


def main():
    n_seed, n_train, n_test = (int(x) for x in (sys.argv[1:] + ['20', '40000', '2000'][len(sys.argv) - 1:]))
    t0, test, rng = time.time(), walls([2, 0], n_test), np.random.default_rng([3, 0])
    truth = [Truth(rng) for _ in test]
    fixed, lam = {}, {}
    for c, tag in ((False, '原始'), (True, '校正')):
        tune = walls([4, 0], 2000)                            # 只用来挑 λ，不是测试墙面
        cost = [np.mean([sum(COST[a] for a in threshold(w, c, l)) for w in tune]) for l in GRID]
        lam[tag] = GRID[int(np.argmin(cost))]
        for name, f in (('每站都看', always_look), ('固定阈值', threshold), ('调过的阈值', lambda w, c: threshold(w, c, lam[tag])), ('最优参考', optimal)):
            fixed[f'{name}，{tag} σ 检查'] = np.array([score(w, t, f(w, c), c) for w, t in zip(test, truth)])
    print('λ', lam, f'{time.time() - t0:.0f} s', flush=True)
    with Pool(min(14, n_seed * 4)) as pool:
        learned = {}
        for name, seed, m in pool.imap_unordered(job, [(n, s, n_train, n_test) for s in range(n_seed) for n in LEARN]): learned.setdefault(name, {})[seed] = m
    print(f'{time.time() - t0:.0f} s', flush=True)

    boot = np.random.default_rng(20261227); rows, diff = [], []
    per = {k: np.array([v]) for k, v in fixed.items()} | {k: np.array([v[s] for s in sorted(v)]) for k, v in learned.items()}   # 做法 → 种子 × 墙 × 指标
    for k, m in per.items():
        tot = m.sum((0, 1)); t = m[..., 0].mean(1)
        rows.append({'做法': k, '额外时间_s': round(t.mean(), 1), '各种子最小': round(t.min(), 1), '各种子最大': round(t.max(), 1), '超差率_%': round(100 * tot[2] / tot[1], 2),
                     '刚好放行的站数': int(tot[3]), '刚好放行中的超差率_%': round(100 * tot[4] / max(tot[3], 1), 2), '含返工总时间_s': round(t.mean() + P.T_REWORK * m[..., 2].mean(), 1),
                     '看标记': round(m[..., 5].mean(), 2), '返回': round(m[..., 6].mean(), 2), '暂缓': round(m[..., 7].mean(), 2)})
    for tag in ('原始', '校正'):
        q = per[f'Q-learning，{tag} σ 检查'][..., 0].mean(1)
        for ref in ('每站都看', '固定阈值', '调过的阈值', '最优参考'):
            r = per[f'{ref}，{tag} σ 检查'][0, :, 0].mean(); d = q - r
            b = [d[boot.integers(0, len(d), len(d))].mean() for _ in range(10000)]
            diff.append({'σ': tag, '对照': ref, '对照的额外时间_s': round(r, 1), '差_s': round(d.mean(), 2), '下限': round(np.percentile(b, 2.5), 2), '上限': round(np.percentile(b, 97.5), 2), '相对_%': round(100 * d.mean() / r, 1)})
    for name, data in (('第二部分_各做法', rows), ('第二部分_与对照之差', diff)):
        with open(f'结果/{name}.csv', 'w', encoding='utf-8-sig', newline='') as f: w = csv.DictWriter(f, list(data[0])); w.writeheader(); w.writerows(data)
        for r in data: print(r)
    print('λ', lam)


if __name__ == '__main__': main()
