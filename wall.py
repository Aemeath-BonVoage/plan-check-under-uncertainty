"""随机墙面，以及真实误差的产生。"""
import numpy as np
import params as P
from checker import in_view


class Wall:
    """一面墙：站位 u、允许误差 T、看不看得到标记、离最近可见范围多远。"""

    def __init__(self, rng, tols=P.TOLS):
        self.u = [P.STEP * (i + 1) for i in range(P.N_STATION)]
        tag = [0.0]
        while tag[-1] < self.u[-1]: tag.append(tag[-1] + float(rng.choice(P.GAPS)))
        self.tag = tag
        self.tol = [float(x) for x in rng.choice(tols, P.N_STATION)]
        self.vis = [any(in_view(u, t) for t in tag) for u in self.u]
        self.back = [0.0 if v else min(min(abs(u - t - P.VIEW[0]), abs(u - t - P.VIEW[1])) for t in tag)
                     for u, v in zip(self.u, self.vis)]


class Truth:
    """一面墙上的随机数先抽好，各种做法共用，比较才公平。"""

    def __init__(self, rng):
        n = P.N_STATION
        self.bias = rng.normal(P.TRUE_BIAS, P.TRUE_BIAS_SD)
        self.look = rng.normal(0, P.TRUE_SEEN_SD, n + 1)     # 每次看标记的随机误差；最后一个用于开工
        self.move = rng.normal(0, 1, n)                      # 每走一站的漂移
        self.ret = rng.normal(0, 1, n)                       # 返回标记再过来的漂移

    def run(self, wall, acts):
        """按动作序列求每站切割时的真实误差（mm）。"""
        x, out = self.look[-1], []
        for i, a in enumerate(acts):
            x += self.move[i] * (P.TRUE_VAR_PER_M * P.STEP) ** 0.5
            if a == 1: x = self.look[i]
            if a == 2: x = self.look[i] + self.ret[i] * (P.TRUE_VAR_PER_M * wall.back[i]) ** 0.5
            out.append(self.bias * wall.u[i] + x)
        return out
