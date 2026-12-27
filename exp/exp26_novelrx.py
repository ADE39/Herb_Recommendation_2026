"""实验26: "新方子"假设 —— 测试集的处方是否与训练集的处方不相交?

README: "训练集与测试集按整条处方记录划分". 若划分以处方为单位(同一方子的记录
不跨训练/测试), 则测试记录的方子在训练集中无近重复, 而后缀验证集里有大量
近重复方子可被记住 -> 解释 平台分 = 0.82 x 后缀分.

检验(三个独立可观测的测试集统计量):
  (a) 测试集多症状记录占 34.4% (train 29.1%)
  (b) 测试集含稀有症状(<=19次)记录占 9.6% (train 4.6%)
  (c) 线上配置平台分 0.19119 (后缀 0.23357)
若"方子无近重复"的验证记录在这三项上都与测试集吻合, 假设成立。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, hits_from_top, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
prefix, val_ids = all_train[:cut], all_train[cut:]
n, m = len(prefix), len(val_ids)
Ytr = np.zeros((n, 805), dtype=np.float32)
for r, u in enumerate(prefix):
    Ytr[r, list(labels[u])] = 1.0
Y = np.zeros((m, 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
gtr, g = Ytr.sum(1), Y.sum(1)
inter = (Y @ Ytr.T)                    # [m, n]
union = g[:, None] + gtr[None, :] - inter
J = inter / union                      # 处方Jaccard
# 仅限"同一主症(首位症状)"的记录间的最大方子相似度
chief_tr = np.array([features[u][0] for u in prefix])
chief_va = np.array([features[u][0] for u in val_ids])
same = chief_va[:, None] == chief_tr[None, :]
J_same = np.where(same, J, -1.0)
mx_any, mx_same = J.max(1), J_same.max(1)
print('验证记录的"最近方子相似度"(对任意前缀记录): 中位数 %.3f, 均值 %.3f' % (np.median(mx_any), mx_any.mean()))

# 线上配置的预测
z = np.load(CACHE / 'retr_suffix.npz')
nv = z['n_vec']
L = z['L_log'].astype(np.float32)
K = {'p3': np.log1p(np.maximum(z['K50p3'], 0)).astype(np.float32),
     'p2': np.log1p(np.maximum(z['K50p2'], 0)).astype(np.float32),
     'k100': np.log1p(np.maximum(z['K100p2'], 0)).astype(np.float32)}
M = {k: np.load(CACHE / f'{k}_suffix.npy').astype(np.float32) for k in ['mlp', 'symdrop30']}
S = np.zeros_like(L)
for sel, mk, wl, tau, wk, kk in [(nv == 0, 'mlp', 1.0, 0.05, 1.5, 'p3'), (nv == 1, 'mlp', 1.0, 0.5, 1.5, 'p3'),
                                 ((nv >= 2) & (nv <= 3), 'symdrop30', 2.0, 5.0, 1.0, 'p2'), (nv >= 4, 'symdrop30', 1.0, 5.0, 1.0, 'k100')]:
    a = (nv / (nv + tau)) * wl
    S[sel] = M[mk][sel] + (a[sel])[:, None] * L[sel] + wk * K[kk][sel]
top = f1_topk(S)
hit = np.take_along_axis(Y, top, 1).sum(1)
f1 = 2 * hit / (5 + g)
nsym = np.array([len(features[u]) for u in val_ids])
from collections import Counter
sc = Counter()
for u in prefix:
    sc.update(features[u])
rare = np.array([any(sc.get(s, 0) <= 19 for s in features[u]) for u in val_ids])
print('测试集参照: 多症状 34.4%% | 含稀有症状 9.6%% | 平台分 0.1912 | 平均命中(若|G|≈6.6) ≈ 1.11')
print()
print('%-34s %6s %8s %9s %8s %8s' % ('验证记录子集', '占比', '多症状', '稀有症状', 'F1@5', '平均命中'))
for name, mx in [('任意前缀记录', mx_any), ('同主症的前缀记录', mx_same)]:
    for thr in [1.0, 0.75, 0.5, 0.34, 0.2]:
        novel = mx < thr - 1e-9          # 方子无达到该相似度的近重复
        if novel.sum() < 50:
            continue
        print('%-22s J<%.2f  %5.1f%% %8.3f %9.3f %8.5f %8.3f' % (
            name, thr, 100 * novel.mean(), (nsym[novel] >= 2).mean(), rare[novel].mean(),
            f1[novel].mean(), hit[novel].mean()))
    print()
print('全体验证记录:                      %5.1f%% %8.3f %9.3f %8.5f %8.3f' % (
    100.0, (nsym >= 2).mean(), rare.mean(), f1.mean(), hit.mean()))
