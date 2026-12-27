"""附：步骤检查的功能测试。300 个任务，正确步骤和六类改错。"""
import csv
import numpy as np
np.set_printoptions(legacy="1.25")
from checker import check_plan
from judge import execute
from plans import KINDS, classic_plan, random_task, spoil

rng, tasks = np.random.default_rng(20261227), []
while len(tasks) < 300:
    t = random_task(rng); p = classic_plan(t)
    if p: tasks.append((t, p))
rows = []
for kind in ('正确',) + KINDS:
    n = dict(份数=0, 判定不合格=0, 原始漏判=0, 校正漏判=0, 原始误判=0, 校正误判=0)
    for t, p in tasks:
        tt, pp = (t, p) if kind == '正确' else spoil(t, p, kind, rng)
        good, _ = execute(tt, pp, rng); n['份数'] += 1; n['判定不合格'] += not good
        for tag in ('原始', '校正'):
            passed = not check_plan(tt, pp, tag == '校正')
            n[tag + '漏判'] += passed and not good; n[tag + '误判'] += good and not passed
    rows.append({'类型': kind, **n}); print(rows[-1])
with open('结果/附_功能测试.csv', 'w', encoding='utf-8-sig', newline='') as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
