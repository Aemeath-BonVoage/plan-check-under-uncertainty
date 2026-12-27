"""第三步的核对。python test_online.py"""
import numpy as np
import params as P
from checker import sigma_filter
from judge import execute
from online import GRID, Q, S2, Alarm, Fixed, Known, Online, ground, ok, run

rng = np.random.default_rng(1)
# 1 检查条件与第一步的检查程序一致（m = 1，标记可见时的校正）
for _ in range(3000):
    d, u, T = rng.random() * 2, rng.random() * 2.2, float(rng.choice(P.TOLS)); a = P.K * (sigma_filter(d) ** 2 + (P.BIAS_COEF * u) ** 2) ** 0.5
    assert abs(a - T) < 1e-9 or ok(1, d, u, T) == (a <= T)
# 2 逐次更新与一次算完的后验一致；分位数随 p 增大
seen = [(rng.normal(0, 4), rng.random() + 0.1) for _ in range(12)]; g = Online(0.7)
for nu, d in seen: g.see(nu, d)
lp = -0.5 * ((np.log(GRID) - 0.35) / 0.6) ** 2 + sum(np.log(np.exp(-nu * nu / 2 / (2 * S2 + GRID * Q * d)) / np.sqrt(2 * S2 + GRID * Q * d)) for nu, d in seen)
w = np.exp(lp - lp.max()); assert abs(np.interp(0.7, np.cumsum(w) / w.sum(), GRID) - g.m) < 1e-9
# 3 观测次数足够多时，估计值接近真值（真实增长与滤波器取值之比为 1.29）
for k in (1.0, 3.0):
    g = Online(0.5)
    for _ in range(3000): d = 0.1 + rng.random(); g.see(rng.normal(0, np.sqrt(2 * P.TRUE_SEEN_SD ** 2 + k * P.TRUE_VAR_PER_M * d)), d)
    assert abs(g.m / (k * P.TRUE_VAR_PER_M / Q) - 1) < 0.12, (k, g.m)
# 4 各组使用同一批随机数；运行一组不影响另一组
G = [ground(np.random.default_rng((5, i)), [2.0] * 4) for i in range(40)]
a = [run(s, Online(0.6)) for s in G]; [run(s, Alarm(4)) for s in G]; assert a == [run(s, Online(0.6)) for s in G]
# 5 每条槽要么切割，要么暂缓；倍数越大越保守
for s in G:
    for m in (Fixed(1, False), Fixed(3), Known(0.7), Online(0.6)):
        for (t, *_), r in zip(s, run(s, m)): assert r[2] + r[3] == len(t['要求'])
cut = [sum(r[3] for s in G for r in run(s, Fixed(m))) for m in (1, 2, 4, 8)]; assert cut == sorted(cut, reverse=True)
# 6 把动作交给另写的判定程序执行，超差率应当一致
n = bad = cuts = over = 0; H = [ground(np.random.default_rng((6, i)), [3.0] * 4) for i in range(500)]
for s in H:
    tr = []; r = run(s, Fixed(1, False), tr); cuts += sum(x[3] for x in r); over += sum(x[4] for x in r)
    for t, k, acts in tr:
        done = [o for x, o in acts if x == '切割']; task = {**t, '要求': done, '误差倍数': k}; plan = [{'动作': x, '对象': o} for x, o in acts]
        for _ in range(3): f = execute(task, plan, rng)[1]; assert set(f) <= {'误差超限'}, f; bad += f.count('误差超限'); n += len(done)
p, q = over / cuts, bad / n; se = (p * (1 - p) / cuts + q * (1 - q) / n) ** 0.5; print(f'超差率：本程序 {100 * p:.2f} %，判定程序 {100 * q:.2f} %，相差 {abs(p - q) / se:.1f} 倍标准误'); assert abs(p - q) < 3 * se
print('第三步的核对全部通过')
