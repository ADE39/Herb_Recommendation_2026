"""核查: 测试集中过度代表症状的记录, 其伴随症状结构是否与训练集一致?

对每个过度代表的主症 s: 比较 P(伴随症状 | 主症=s) 在训练集与测试集中的差异(JS散度),
并与"随机重抽训练集同样多条"得到的零分布对照(控制条数不同带来的噪声)。
若测试集该主症记录来自不同来源(如中成药说明书), 伴随症状分布会显著不同。
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

from data import load_data

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
tr = sorted(labels)
r = len(test) / (len(test) + len(tr))
cs = np.zeros(390); ct = np.zeros(390)
for u in tr:
    cs[features[u]] += 1
for u in test:
    ct[test[u]] += 1
tot = cs + ct
z = (ct - tot * r) / np.sqrt(tot * r * (1 - r) + 1e-9)


def cond_dist(groups):
    """groups: {主症: [伴随症状Counter, 条数]} -> 平滑后的条件分布矩阵 [390, 390]."""
    P = np.full((390, 390), 0.5)
    for s, (cnt, n) in groups.items():
        for t, c in cnt.items():
            P[s, t] += c
    return P / P.sum(1, keepdims=True)


def build(ids, fs):
    g = {}
    for u in ids:
        f = fs[u]
        g.setdefault(f[0], [Counter(f[1:]), 0])
        g[f[0]][1] += 1
    return g


G_tr, G_te = build(tr, features), build(test, test)
P_tr, P_te = cond_dist(G_tr), cond_dist(G_te)
rng = np.random.default_rng(0)
print('%-8s %6s %6s   %-22s %-22s' % ('主症', '训练', '测试', 'JS(训练,测试)', 'JS零分布: 均值  95%分位'))
rows = []
for s in np.argsort(-z)[:30]:
    if G_tr.get(s, [None, 0])[1] < 15 or G_te.get(s, [None, 0])[1] < 15:
        continue
    a, b = P_tr[s], P_te[s]
    js = 0.5 * (a * np.log(a / ((a + b) / 2)) + b * np.log(b / ((a + b) / 2))).sum()
    recs = [u for u in tr if features[u][0] == s]
    null = []
    for _ in range(200):
        sub = [recs[i] for i in rng.integers(0, len(recs), G_te[s][1])]     # 从训练集有放回抽同样多条
        q = cond_dist(build(sub, features))[s]
        null.append(0.5 * (a * np.log(a / ((a + q) / 2)) + q * np.log(q / ((a + q) / 2))).sum())
    null = np.array(null)
    rows.append((symptoms[s], js, null.mean(), np.percentile(null, 95), G_tr[s][1], G_te[s][1]))
    print('%-8s %6d %6d   %-22.4f %.4f  %.4f   %s' % (symptoms[s], G_tr[s][1], G_te[s][1], js, null.mean(), np.percentile(null, 95),
                                                '<< 结构不同' if js > np.percentile(null, 99) else ''))
# 对照组: 代表不足/正常的常见症状
print()
print('对照(未过度代表的大症状):')
for name in ['腹痛', '头痛', '呕吐', '痫', '壮热', '烦躁', '恶心', '心烦', '盗汗', '恶寒']:
    s = symptoms.index(name)
    a, b = P_tr[s], P_te[s]
    js = 0.5 * (a * np.log(a / ((a + b) / 2)) + b * np.log(b / ((a + b) / 2))).sum()
    recs = [u for u in tr if features[u][0] == s]
    null = []
    for _ in range(200):
        sub = [recs[i] for i in rng.integers(0, len(recs), G_te[s][1])]
        q = cond_dist(build(sub, features))[s]
        null.append(0.5 * (a * np.log(a / ((a + q) / 2)) + q * np.log(q / ((a + q) / 2))).sum())
    null = np.array(null)
    print('%-8s %6d %6d   JS %.4f   零分布均值 %.4f  95%%分位 %.4f  %s' % (
        name, G_tr[s][1], G_te[s][1], js, null.mean(), np.percentile(null, 95), '<< 结构不同' if js > np.percentile(null, 99) else ''))
