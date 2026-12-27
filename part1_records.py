"""第一部分：用 382 次到站记录检验“2σ' ≤ T 才放行”。"""
import csv
import numpy as np
np.set_printoptions(legacy="1.25")
import params as P
from checker import sigma_corrected

R = list(csv.DictReader(open('数据/到站记录.csv', encoding='utf-8-sig')))
seed = np.array([int(r['种子']) for r in R]); seen = np.array([r['看到标记'] == '1' for r in R])
u, e, s = (np.array([float(r[k]) for r in R]) for k in ('真值u_m', '误差_u', 'σ_u'))
seeds = np.unique(seed)

# 校正系数：每次留出一个种子，用其余种子重新定
corr = np.empty(len(R))
for k in seeds:
    a, b = seen & (seed != k), ~seen & (seed != k)
    bias = float(u[a] @ e[a] / (u[a] @ u[a])); blind = float(np.sqrt(np.mean((e[b] / s[b]) ** 2)))
    for i in np.where(seed == k)[0]: corr[i] = sigma_corrected(s[i], u[i], bool(seen[i]), bias, blind)

rng = np.random.default_rng(20261227)
groups = [np.where(seed == k)[0] for k in seeds]
boot = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(10000)]


def rates(idx, sig, T):
    """漏判率：超差却放行；误判率：没超差却拒绝。"""
    ok, over = P.K * sig[idx] <= T, np.abs(e[idx]) > T
    return (np.nan if not over.any() else 100 * np.mean(ok[over])), 100 * np.mean(~ok[~over])


rows, ci = [], lambda v: [round(float(x), 1) for x in np.nanpercentile(v, [2.5, 97.5])]
for T in (3.0, 2.0, 4.0, 5.0):
    B = np.array([[*rates(i, s, T), *rates(i, corr, T)] for i in boot])
    for j, (name, sig) in enumerate((('原始', s), ('校正', corr))):
        m, f = rates(np.arange(len(R)), sig, T); over = np.abs(e) > T
        rows.append({'T_mm': T, '取法': name, '超差站数': int(over.sum()), '放行站数': int((P.K * sig <= T).sum()), '超差却放行': int(((P.K * sig <= T) & over).sum()),
                     '漏判率_%': round(m, 1), '漏判率区间': ci(B[:, 2 * j]), '误判率_%': round(f, 1), '误判率区间': ci(B[:, 2 * j + 1])})
    rows.append({'T_mm': T, '取法': '原始 − 校正', '漏判率_%': round(rows[-2]['漏判率_%'] - rows[-1]['漏判率_%'], 1), '漏判率区间': ci(B[:, 0] - B[:, 2]),
                 '误判率_%': round(rows[-2]['误判率_%'] - rows[-1]['误判率_%'], 1), '误判率区间': ci(B[:, 1] - B[:, 3])})
with open('结果/第一部分.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
