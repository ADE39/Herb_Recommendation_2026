"""实验37: "新方子口径"的查表统计 —— 只用自身无近重复的训练记录计数。

大组(如[咳嗽])在训练集中有数百条"无近重复方子"的记录, 其药味边际分布估计精确,
且与测试总体(新方子)同分布。模型按全体记录训练, 估计的是被重复方子主导的分布。
本实验把"无近重复记录计数"作为信号叠加到纯模型上, 与"按记录计数"对照。
划分A(随机10%), 仅在新方子验证记录上评估。
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import f1_topk, load_all
from novelkit import unique_mask

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
Yn, gn = Y[novel], Y[novel].sum(1)


def f1n(S):
    return (2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn)).mean()


def zs(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)


uniq = unique_mask(features, labels, train_ids)
pos = {u: i for i, u in enumerate(train_ids)}
cu, cr, nuq, nrc = defaultdict(Counter), defaultdict(Counter), Counter(), Counter()
for u in train_ids:
    k = tuple(sorted(features[u]))
    cr[k].update(labels[u])
    nrc[k] += 1
    if uniq[pos[u]]:
        cu[k].update(labels[u])
        nuq[k] += 1
C_uniq, C_rec = (np.zeros((len(val_ids), 805), dtype=np.float32) for _ in range(2))
n_u, n_r = np.zeros(len(val_ids)), np.zeros(len(val_ids))
for r, u in enumerate(val_ids):
    k = tuple(sorted(features[u]))
    if k in cr:
        for i, c in cu[k].items():
            C_uniq[r, i] = c
        for i, c in cr[k].items():
            C_rec[r, i] = c
        n_u[r], n_r[r] = nuq[k], nrc[k]

S0 = zs(np.load(CACHE / 'mlp_symdrop0.3_val.npy').astype(np.float32))
b = f1n(S0)
print('纯symdrop30(标准化): %.5f | 新方子验证 %d 条, 其中在训练集有同组合的无近重复记录: %d 条' % (
    b, novel.sum(), (novel & (n_u > 0)).sum()))
for lo, hi in [(1, 4), (5, 19), (20, 10**6)]:
    sel = novel & (n_u >= lo) & (n_u <= hi)
    print('   同组合无近重复记录数 %s-%s: %d 条  模型F1=%.5f' % (lo, hi if hi < 10**5 else '∞', sel.sum(),
                                                 (2 * np.take_along_axis(Y[sel], f1_topk(S0[sel]), 1).sum(1) / (5 + Y[sel].sum(1))).mean()))
print()
print('叠加信号 (权重w, 仅用于同组合无近重复记录数>=m的记录):')
print('  %-26s' % '信号' + ''.join('   w=%.2f ' % w for w in [0.1, 0.2, 0.3, 0.5]))
for name, C in [('无近重复记录计数 log1p', C_uniq), ('按记录计数 log1p', C_rec)]:
    Z = zs(np.log1p(C))
    for m in [1, 5, 20]:
        line = '  %-24s m>=%-2d' % (name, m)
        for w in [0.1, 0.2, 0.3, 0.5]:
            S = S0.copy()
            sel = novel & (n_u >= m)
            S[sel] = S0[sel] + w * Z[sel]
            line += '  %+.5f' % (f1n(S) - b)
        print(line, flush=True)
# 概率空间的几何混合: log p~ = (1-lam)*z(S0) + lam*log(c/n + eps)
print()
print('几何混合 (仅 n_uniq>=20 的大组):')
for lam in [0.1, 0.2, 0.3, 0.5]:
    S = S0.copy()
    sel = novel & (n_u >= 20)
    P = C_uniq[sel] / np.maximum(n_u[sel][:, None], 1)
    S[sel] = (1 - lam) * S0[sel] + lam * 4.0 * np.log(P + 0.02)      # 4.0: 把log概率拉伸到z分数尺度
    print('   lam=%.2f: %+.5f' % (lam, f1n(S) - b))
