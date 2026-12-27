"""何时重新看标记：固定阈值、动态规划、Q-learning。

动作：0 直接切，1 看标记再切，2 返回标记再切，3 暂缓。
"""
from functools import lru_cache
import random
import params as P
from checker import allowed, sigma_filter, sigma_used

COST = (0.0, P.T_LOOK, P.T_RETURN, P.T_DEFER)


def after(wall, i, a, L):
    """做完动作 a 时，离上次看到标记走了多远。"""
    return {0: L, 1: 0.0, 2: wall.back[i], 3: L}[a]


def options(wall, i, L, corrected):
    """检查程序放行的动作。暂缓总是可以。"""
    u, t = wall.u[i], wall.tol[i]
    ok = [a for a in (0, 1, 2) if (a == 0 or wall.vis[i] == (a == 1)) and allowed(after(wall, i, a, L), u, t, corrected)]
    return ok + [3]


def rollout(wall, choose):
    """从头走到尾。choose(i, L) → 动作。"""
    L, acts = 0.0, []
    for i in range(P.N_STATION):
        L += P.STEP
        a = choose(i, L); acts.append(a)
        L = after(wall, i, a, L)
    return acts


def threshold(wall, corrected, lam=1.0):
    """2σ' ≤ λT 就直接切，否则重新观测。λ = 1 就是“检查不通过才重新观测”。"""
    def choose(i, L):
        ok = options(wall, i, L, corrected)
        if 0 in ok and P.K * sigma_used(L, wall.u[i], corrected) <= lam * wall.tol[i]: return 0
        return next(a for a in (1, 0, 2, 3) if a in ok)
    return rollout(wall, choose)


def always_look(wall, corrected):
    return rollout(wall, lambda i, L: next(a for a in (1, 0, 2, 3) if a in options(wall, i, L, corrected)))


def optimal(wall, corrected):
    """整面墙已知时的最少时间（动态规划），只作参考。"""
    @lru_cache(None)
    def best(i, L):
        if i == P.N_STATION: return 0.0, None
        L = round(L + P.STEP, 6)
        return min((COST[a] + best(i + 1, round(after(wall, i, a, L), 6))[0], a) for a in options(wall, i, L, corrected))
    acts, L = [], 0.0
    for i in range(P.N_STATION):
        a = best(i, round(L, 6))[1]; acts.append(a)
        L = after(wall, i, a, round(L + P.STEP, 6))
    return acts


class QLearning:
    """表格型 Q-learning。

    状态：离上次看到标记走了几站，这一站的情况，后两站的 T 和能否看到标记。
    奖励：负的时间。不设检查时，超差一次再罚 T_REWORK。
    更新：Q(s,a) ← Q(s,a) + α [ r + max Q(s',·) − Q(s,a) ]，折扣因子取 1，因为每面墙的站数有限。
    """

    def __init__(self, seed, shield=True, corrected=True, train_error=None):
        self.rng = random.Random(seed)
        self.shield, self.corrected, self.train_error = shield, corrected, train_error
        self.q, self.n = {}, {}

    def state(self, wall, i, L, ok):
        nxt = tuple((wall.tol[j], wall.vis[j]) if j < P.N_STATION else None for j in (i + 1, i + 2))
        here = tuple(ok) if self.shield else (wall.tol[i], wall.vis[i])
        return min(int(L / P.STEP + 0.999), 8), here, nxt

    def actions(self, wall, i, L):
        return options(wall, i, L, self.corrected) if self.shield else [0, 1 if wall.vis[i] else 2, 3]

    def greedy(self, s, ok, tried_only=False):
        v = self.q.get(s)
        if v is None: return ok[0]
        if tried_only: ok = [a for a in ok if self.n[s][a]] or ok    # 测试时不选没试过的动作
        return max(ok, key=lambda a: v[a])

    def reward(self, wall, i, a, L):
        r = -COST[a]
        if not self.shield and a != 3:                       # 训练时的误差按哪一种 σ 产生
            u = wall.u[i]
            if self.train_error == '滤波器': e = self.rng.gauss(0, sigma_filter(L))
            else: e = self.rng.gauss(P.TRUE_BIAS, P.TRUE_BIAS_SD) * u + self.rng.gauss(0, (P.TRUE_SEEN_SD ** 2 + P.TRUE_VAR_PER_M * L) ** 0.5)
            if abs(e) > wall.tol[i]: r -= P.T_REWORK
        return r

    def train(self, walls):
        total = len(walls)
        for ep, wall in enumerate(walls):
            eps = max(0.02, 0.5 * (1 - ep / (0.8 * total)))  # 探索率由 0.5 逐渐降到 0.02
            L = P.STEP; ok = self.actions(wall, 0, L); s = self.state(wall, 0, L, ok)
            for i in range(P.N_STATION):
                a = self.rng.choice(ok) if self.rng.random() < eps else self.greedy(s, ok)
                L2 = after(wall, i, a, L); r = self.reward(wall, i, a, L2)
                if i + 1 < P.N_STATION:
                    L2 += P.STEP; ok2 = self.actions(wall, i + 1, L2); s2 = self.state(wall, i + 1, L2, ok2)
                    v2 = self.q.get(s2); target = r + (max(v2[b] for b in ok2) if v2 else 0.0)
                else: ok2 = s2 = None; target = r
                v = self.q.setdefault(s, [0.0] * 4); n = self.n.setdefault(s, [0] * 4)
                n[a] += 1; v[a] += max(n[a] ** -0.7, 0.002) * (target - v[a])   # 学习率随访问次数减小
                L, ok, s = L2, ok2, s2
        return self

    def act(self, wall):
        def choose(i, L):
            ok = self.actions(wall, i, L)
            return self.greedy(self.state(wall, i, L, ok), ok, tried_only=True)
        return rollout(wall, choose)
