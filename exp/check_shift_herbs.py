"""核查: 测试集过度代表的症状, 其训练记录的用药是否有独立的特征(可被系统性利用的偏移)。

若含这些症状的训练记录在用药上构成一个特征鲜明的子群(某些药的出现率远高于其余记录),
而测试集又过度代表这类记录, 则测试集的用药分布相对训练集存在可预测的偏移 ——
这正是"按测试构成给训练加权"能否奏效的前提。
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
hf = Counter()
for u in tr:
    hf.update(labels[u])
name = {n: h for h, n in enumerate(herbs)}
print('含耆/芪的药名:', [(herbs[h], hf[h]) for h in range(805) if '耆' in herbs[h] or '芪' in herbs[h]])
print('常见药的训练频次:', {n: hf[name[n]] for n in ['黄芪', '党参', '人参', '丹参', '熟地黄', '山药', '枸杞子', '当归', '白术', '茯苓', '甘草', '桂枝', '麦冬', '五味子'] if n in name})
r = len(test) / (len(test) + len(tr))
cs, ct = np.zeros(390, dtype=int), np.zeros(390, dtype=int)
for u in tr:
    cs[features[u]] += 1
for u in test:
    ct[test[u]] += 1
tot = cs + ct
z = (ct - tot * r) / np.sqrt(tot * r * (1 - r) + 1e-9)
over = [s for s in range(390) if z[s] > 4 and tot[s] >= 100 and symptoms[s] != '咳嗽']
is_over = set(over)
A = [u for u in tr if is_over.intersection(features[u])]
B = [u for u in tr if not is_over.intersection(features[u])]
print('过度代表症状(除咳嗽, 共%d个): %s' % (len(over), ' '.join(symptoms[s] for s in over)))
print('训练集中含这些症状的记录 %d 条, 不含的 %d 条' % (len(A), len(B)))


def rate(ids):
    c, n = Counter(), 0
    for u in ids:
        c.update(labels[u])
        n += 1
    return {h: c[h] / n for h in c}


pa, pb = rate(A), rate(B)
lift = sorted(((pa[h] / (pb.get(h, 0) + 1e-9), h) for h in pa if pa[h] >= 0.04), reverse=True)
print('含这些症状的训练记录中, 相对其余记录最被富集的药 (出现率倍数 / 该子群内出现率):')
print('   ' + '  '.join('%s %.1fx/%.0f%%' % (herbs[h], l, 100 * pa[h]) for l, h in lift[:24]))
print('平均药味数: 含 %.2f, 不含 %.2f' % (np.mean([len(labels[u]) for u in A]), np.mean([len(labels[u]) for u in B])))
# 子群内处方是否更集中(可预测性): 按主症的留一预言机
Y = np.zeros((len(tr), 805), dtype=np.float32)
for i, u in enumerate(tr):
    Y[i, list(labels[u])] = 1.0
idx = {u: i for i, u in enumerate(tr)}
for nm, ids in [('含过度代表症状', A), ('其余', B)]:
    groups = {}
    for u in ids:
        groups.setdefault(features[u][0], []).append(idx[u])
    sc = []
    for g in groups.values():
        if len(g) < 11:
            continue
        cnt = Y[g].sum(0)
        for i in g:
            top = np.argsort(-(cnt - Y[i]), kind='stable')[:5]
            sc.append(2 * Y[i, top].sum() / (5 + Y[i].sum()))
    print('按主症留一预言机(组>=10, 可预测性): %s %.4f (覆盖%d条)' % (nm, np.mean(sc), len(sc)))
