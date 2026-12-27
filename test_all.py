"""核对程序本身有没有写错。python test_all.py"""
import random
import numpy as np
import params as P
from checker import allowed, check_plan, sigma_filter
from judge import execute
from plans import KINDS, classic_plan, random_task, spoil
from policies import COST, QLearning, after, always_look, optimal, options, threshold
from wall import Truth, Wall

rng = np.random.default_rng(1); W = [Wall(rng) for _ in range(300)]
cost = lambda a: sum(COST[x] for x in a)

# 1 动态规划不比任何一种做法差；小墙面上和穷举一致
agent = QLearning(0).train([Wall(np.random.default_rng([9, k])) for k in range(3000)])
for w in W:
    for c in (False, True):
        o = cost(optimal(w, c)); assert all(o <= cost(f(w, c)) + 1e-9 for f in (always_look, threshold, lambda w, c: threshold(w, c, 0.6)))
    assert cost(optimal(w, True)) <= cost(agent.act(w)) + 1e-9
n0, P.N_STATION = P.N_STATION, 6
for w in W[:40]:
    def brute(i, L):
        if i == 6: return 0.0
        L += P.STEP; return min(COST[a] + brute(i + 1, after(w, i, a, L)) for a in options(w, i, L, True))
    assert abs(brute(0, 0.0) - cost(optimal(w, True))) < 1e-9
P.N_STATION = n0

# 2 所有带检查的做法，每一刀都满足 2σ' ≤ T
for w in W[:100]:
    for c in (False, True):
        for f in (always_look, threshold, optimal):
            L = 0.0
            for i, a in enumerate(f(w, c)):
                L = after(w, i, a, L + P.STEP); assert a == 3 or allowed(L, w.u[i], w.tol[i], c)

# 3 真实误差的方差和公式一致：一直不看标记，第 18 站
r = np.random.default_rng(2); x = [Truth(r).run(W[0], [0] * 18)[17] for _ in range(40000)]; u = W[0].u[17]
th = P.TRUE_SEEN_SD ** 2 + P.TRUE_VAR_PER_M * u + (P.TRUE_BIAS_SD * u) ** 2
assert abs(np.var(x) / th - 1) < 0.03 and abs(np.mean(x) - P.TRUE_BIAS * u) < 0.1

# 4 滤波器的 σ：走 0.5 m 与记录里 0.5 m 附近的中位数（约 2.3～2.7）相符
assert 2.2 < sigma_filter(0.5) < 2.8

# 5 步骤检查：正确步骤全部放行；每类改错至少有大部分被查出
r, done = np.random.default_rng(3), 0
while done < 100:
    t = random_task(r); p = classic_plan(t)
    if not p: continue
    done += 1; assert check_plan(t, p) == []
    for k in KINDS[2:]: assert check_plan(*spoil(t, p, k, r)), k
# 6 判定程序：误差设为零时，正确步骤一定合格
save = (P.TRUE_BIAS, P.TRUE_BIAS_SD, P.TRUE_SEEN_SD, P.TRUE_VAR_PER_M); P.TRUE_BIAS = P.TRUE_BIAS_SD = P.TRUE_SEEN_SD = P.TRUE_VAR_PER_M = 0
assert execute(t, p, r)[0]; P.TRUE_BIAS, P.TRUE_BIAS_SD, P.TRUE_SEEN_SD, P.TRUE_VAR_PER_M = save
print('全部通过')
