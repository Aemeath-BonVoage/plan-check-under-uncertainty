"""逐面墙比较 Q-learning（原始 σ 检查，种子 0）和调过的阈值，并选一面墙作图例。"""
import json
import numpy as np
from part2_rl import LEARN, walls
from policies import COST, QLearning, threshold

cost = lambda z: sum(COST[i] for i in z)
W = walls([2, 0], 2000); agent = QLearning(0, **LEARN['Q-learning，原始 σ 检查']).train(walls([1, 0], 40000))
A = [(threshold(w, False, 0.95), agent.act(w)) for w in W]
d = np.array([cost(p) - cost(q) for p, q in A]); r = np.array([p.count(2) - q.count(2) for p, q in A])
info = {'平均省_s': round(d.mean(), 2), '少返回的墙_%': round(100 * np.mean(r > 0), 1), '返回次数相同_%': round(100 * np.mean(r == 0), 1), '多返回_%': round(100 * np.mean(r < 0), 1),
        '少返回的墙平均省_s': round(d[r > 0].mean(), 1), '其余墙平均省_s': round(d[r <= 0].mean(), 1)}
pick = [i for i in range(300) if r[i] == 1 and 3 not in A[i][0] + A[i][1]]; m = np.median(d[pick]); j = min(pick, key=lambda i: abs(d[i] - m)); w = W[j]
json.dump({**info, '墙': j, 'u': w.u, 'T': w.tol, '标记': w.tag, '阈值': A[j][0], 'Q': A[j][1]}, open('结果/例子.json', 'w', encoding='utf-8'), ensure_ascii=False)
print(info, j, A[j], w.tol)
