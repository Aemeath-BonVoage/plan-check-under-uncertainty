"""第三步：执行过程中在线估计误差增长倍数，并据此检查剩余步骤。

一块地面有若干面墙，误差增长倍数 k 相同但未知。检查条件为 2σ' ≤ T，
σ'² = σ₀² + m·q·d + (b·u)²。各组的差别只在 m 怎样取、何时观测标记。
"""
import numpy as np
import params as P
from plans import random_task

GRID = np.geomspace(0.5, 8, 45)                  # m 的取值网格
Q, S2 = P.VAR_PER_M, P.SIGMA_SEEN ** 2
RATIO = P.TRUE_VAR_PER_M / P.VAR_PER_M           # k = 1 时，真实增长与滤波器取值之比


def ok(m, d, u, T):
    """d：上次观测标记以后的路程；u：离参考标记的距离。"""
    return P.K ** 2 * (S2 + m * Q * d + (P.BIAS_COEF * u) ** 2) <= T * T


class Fixed:
    """固定倍数。every：标记可见即观测；否则只在检查不通过时观测。"""
    def __init__(self, m, every=True): self.m, self.every = m, every
    def start(self, k): return self
    def see(self, nu, d): pass


class Known(Fixed):
    """已知真实倍数，乘以统一的余量 c。"""
    def __init__(self, c): self.c, self.every = c, True
    def start(self, k): return Fixed(self.c * k * RATIO)


class Alarm(Fixed):
    """新息超过 95 % 门限以后，倍数由 1 改为 hi。"""
    def __init__(self, hi): self.hi, self.m, self.every = hi, 1.0, True
    def start(self, k): return Alarm(self.hi)
    def see(self, nu, d):
        if nu * nu > 3.841 * (2 * S2 + Q * d): self.m = self.hi


class Online(Fixed):
    """在线校正：用新息更新 m 的后验分布，取分位数 p 用于检查。"""
    PRIOR = -0.5 * ((np.log(GRID) - 0.35) / 0.6) ** 2
    def __init__(self, p): self.p, self.every, self.lp = p, True, self.PRIOR.copy(); self._set()
    def start(self, k): return Online(self.p)
    def _set(self): w = np.exp(self.lp - self.lp.max()); c = np.cumsum(w) / w.sum(); self.m = float(np.interp(self.p, c, GRID))
    def see(self, nu, d):
        if d < 0.05: return                      # 几乎没有移动，新息不含误差增长的信息
        v = 2 * S2 + GRID * Q * d; self.lp = self.lp - 0.5 * (np.log(v) + nu * nu / v); self._set()


def ground(rng, ks):
    """一块地面。ks：各面墙的倍数。随机数先抽好，各组共用。"""
    out = []
    for k in ks:
        t = random_task(rng); out.append((t, k, rng.normal(P.TRUE_BIAS, P.TRUE_BIAS_SD), rng.normal(0, 1, (len(t['要求']) + 1, 3))))
    return out


def run(walls, method, trace=None):
    """返回每面墙的 [看标记次数, 返回次数, 暂缓数, 切割数, 超差数]。trace 给出时记下动作，供另一程序核对。"""
    g, out = method.start(walls[0][1]), []
    for t, k, b, z in walls:
        if isinstance(method, Known): g = method.start(k)
        look = back = defer = cut = over = 0; u = d = 0.0; x = z[-1, 0] * P.TRUE_SEEN_SD; q = k * P.TRUE_VAR_PER_M; acts = [('收臂', None), ('精对位', 'T0')]
        for i, n in enumerate(t['要求']):
            s, T = t['槽'][n]['u'], t['槽'][n]['T']; tag = min(t['标记'], key=lambda a: abs(t['标记'][a] - s)); tu = t['标记'][tag]
            vis = P.VIEW[0] <= s - tu <= P.VIEW[1]; far = abs(s - u); direct = ok(g.m, d + far, s, T)
            if not direct and not ok(g.m, 0 if vis else abs(s - tu), s, T): defer += 1; continue      # 观测以后仍不满足，直接暂缓，底盘不动
            if vis and (g.every or not direct):
                x += z[i, 0] * (q * far) ** 0.5; new = z[i, 1] * P.TRUE_SEEN_SD; g.see(new - x, d + far); x, d, u = new, 0.0, s; look += 1; acts += [('收臂', None), ('到站', n), ('看标记', tag)]
            elif not direct:
                go = abs(tu - u); x += z[i, 0] * (q * go) ** 0.5; new = z[i, 1] * P.TRUE_SEEN_SD; g.see(new - x, d + go); d = abs(s - tu); x, u = new + z[i, 2] * (q * d) ** 0.5, s; back += 1; acts += [('收臂', None), ('到站', tag), ('看标记', tag), ('到站', n)]
            else: x += z[i, 0] * (q * far) ** 0.5; d += far; u = s; acts += [('收臂', None), ('到站', n)]
            if not ok(g.m, d, u, T): defer += 1; continue                                            # 倍数更新以后不再满足
            cut += 1; over += abs(b * u + x) > T; acts.append(('切割', n))
        out.append((look, back, defer, cut, over))
        if trace is not None: trace.append((t, k, acts))
    return out


def seconds(r, defer=P.T_DEFER):
    """定位耗时，s。r 的最后一维为 [看标记, 返回, 暂缓, 切割, 超差]。"""
    return r[..., 0] * P.T_LOOK + r[..., 1] * P.T_RETURN + r[..., 2] * defer
