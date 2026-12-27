"""核查: 测试集相对训练集, 哪些症状被过度代表? 过度代表的规模有多大?

逐条随机划分下, 每个症状的测试条数应约为 训练条数 x 6753/27012, 波动为二项分布。
列出偏离最大的症状, 并把正向超出部分加总, 作为"测试集额外层"规模的下界估计。
"""
import sys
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
excess = np.maximum(ct - cs * r / (1 - r), 0)
print('整体: 测试占全体的 %.1f%%' % (100 * r))
print('全体条数>=100的症状中, |z|>4 的个数: 过度代表 %d 个, 代表不足 %d 个 (随机划分下期望约0.5个)' % (
    ((z > 4) & (tot >= 100)).sum(), ((z < -4) & (tot >= 100)).sum()))
print()
print('过度代表最严重的25个症状:  症状  训练条数  测试条数  实际占比  z')
for s in np.argsort(-z)[:25]:
    print('   %-8s %6d %7d   %5.1f%%  %+6.1f%s' % (symptoms[s], cs[s], ct[s], 100 * ct[s] / tot[s], z[s],
                                              '   [测试独有]' if cs[s] == 0 else ''))
print()
print('代表不足最严重的10个症状:')
for s in np.argsort(z)[:10]:
    print('   %-8s %6d %7d   %5.1f%%  %+6.1f' % (symptoms[s], cs[s], ct[s], 100 * ct[s] / tot[s], z[s]))
print()
print('正向超出条数合计 %d (占测试症状出现 %.1f%%); 负向缺口合计 %d' % (
    excess.sum(), 100 * excess.sum() / ct.sum(), np.maximum(cs * r / (1 - r) - ct, 0).sum()))
# 多症状记录的过度代表是否集中在这些症状上
over = z > 4
n_multi_tr = np.mean([len(features[u]) >= 2 for u in tr]); n_multi_te = np.mean([len(test[u]) >= 2 for u in test])
print('多症状记录占比: 训练 %.3f  测试 %.3f' % (n_multi_tr, n_multi_te))
print('含"过度代表症状"的测试记录: %d 条 (%.1f%%), 其中多症状 %.3f' % (
    sum(any(over[s] for s in test[u]) for u in test),
    100 * sum(any(over[s] for s in test[u]) for u in test) / len(test),
    np.mean([len(test[u]) >= 2 for u in test if any(over[s] for s in test[u])])))
