"""核查: 测试集里的"测试独有药"能占多大比重?

事实: 药ID按训练序列首次出现顺序分配, ID 675-804 共130味药在训练集出现0次。
若划分是逐条随机的, 一味药要"全在测试集"只能靠运气(总频次1-2的冷僻药), 数量应远少于130,
且在测试标签中占比可忽略。若划分是按章节(文档)整块划出, 则整节归属测试的药会成批出现,
其在测试标签中的占比可能很大 —— 这部分是任何只看训练集的方法都无法预测的。

做法: 在训练序列上模拟"整块划分"(把序列切成等长块, 随机留出20%的块作为验证),
统计"验证独有药"的数量与其在验证标签中的出现次数占比; 与"逐条随机划分"对照。
块长扫描, 看哪种划分方式能复现真实划分的130味。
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
n = len(tr)
M = np.zeros((n, 805), dtype=np.uint8)
for i, u in enumerate(tr):
    M[i, list(labels[u])] = 1
total_occ = M.sum()


def simulate(val_mask):
    tr_mask = ~val_mask
    unseen = M[tr_mask].sum(0) == 0                          # 训练部分出现0次的药
    occ_val = M[val_mask].sum(0)
    only = unseen & (occ_val > 0)                            # "验证独有"药
    rec_hit = (M[val_mask][:, only].sum(1) > 0).mean()       # 含至少一味验证独有药的验证记录占比
    return only.sum(), occ_val[only].sum() / M[val_mask].sum(), rec_hit


rng = np.random.default_rng(0)
print('训练序列 %d 条; 真实划分: 测试独有药 130 味 (占词表 %.1f%%)' % (n, 100 * 130 / 805))
print('%-14s %-16s %-22s %s' % ('划分方式', '验证独有药味数', '占验证标签出现次数', '含独有药的验证记录占比'))
res = np.array([simulate(rng.random(n) < 0.2) for _ in range(20)])
print('%-14s %-16.1f %-22.3f%% %.3f%%' % ('逐条随机', *res.mean(0) * [1, 100, 100]))
for B in (10, 25, 50, 100, 200, 400):
    nb = n // B
    res = []
    for _ in range(20):
        blocks = rng.permutation(nb) < nb * 0.2
        val = np.zeros(n, dtype=bool)
        val[:nb * B] = np.repeat(blocks, B)
        res.append(simulate(val))
    res = np.array(res)
    print('%-14s %-16.1f %-22.3f%% %.3f%%' % ('整块划分 B=%d' % B, *res.mean(0) * [1, 100, 100]))

# 训练序列本身: 药的出现位置有多集中(短窗口覆盖其一半出现次数的比例)
print()
print('训练集中各药出现位置的集中度 (覆盖其50%%出现次数的最短窗口长度 / 随机期望长度):')
ratio = []
for h in range(675):
    pos = np.where(M[:, h] > 0)[0]
    if len(pos) < 40:
        continue
    k = len(pos) // 2
    w = (pos[k - 1:] - pos[:len(pos) - k + 1]).min()
    ratio.append(w / (k * n / len(pos)))
ratio = np.array(ratio)
print('   频次>=40的 %d 味药: 中位数 %.2f, 四分位 %.2f-%.2f (1=完全成节集中, 越大越分散)' % (
    len(ratio), np.median(ratio), *np.percentile(ratio, [25, 75])))
