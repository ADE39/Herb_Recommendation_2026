"""实验2: MLP分数 + 精确匹配计数 + Jaccard近邻投票 的融合调参。

分数融合:  S = S_model + a(n)*w_l*log1p(组内药计数) + w_k*log1p(近邻投票)
其中 a(n) = n/(n+tau)，n为该症状组合在训练集中的记录数。
模型val分数缓存到 exp/cache/Sva_seed{seed}.npy。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import (MLP, Retrieval, bge_mean, f1_topk, hits_from_top, load_all,
                       make_split, multihot, predict, train_mlp)

CACHE = Path(__file__).resolve().parent / 'cache'
CACHE.mkdir(exist_ok=True)

SEED = 2026
RATIO = 0.1
EPOCHS = 80
CFG = dict(hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3, pos_weight=None)

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0

cache_f = CACHE / f'Sva_seed{SEED}_ep{EPOCHS}.npy'
if cache_f.exists():
    Sva = np.load(cache_f)
    print(f'加载缓存模型分数 {cache_f}')
else:
    MH_tr, MH_va = multihot(features, tr_ids), multihot(features, va_ids)
    BG_tr, BG_va = bge_mean(features, tr_ids, sym_bge), bge_mean(features, va_ids, sym_bge)
    Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)
    t0 = time.time()
    model, f1, ep = train_mlp(Xtr, [labels[u] for u in tr_ids], Xva, va_truth,
                              seed=SEED, epochs=EPOCHS, **CFG, verbose=False)
    Sva = predict(model, Xva)
    np.save(cache_f, Sva)
    print(f'MLP trained: best val F1@5={f1:.5f} @ep{ep} ({time.time()-t0:.0f}s), 分数已缓存')

print('纯MLP:            F1@5=%.5f' % hits_from_top(f1_topk(Sva), va_truth))

# ---------- 检索信号 ----------
t0 = time.time()
ret = Retrieval(features, labels, tr_ids)
Lva = np.zeros((len(va_ids), 805))
n_vec = np.zeros(len(va_ids))
for r, u in enumerate(va_ids):
    row = ret.lookup_row(u)
    if row is not None:
        Lva[r] = np.log1p(row)
        n_vec[r] = ret.group_n[ret.key(u)]
print('retrieval lookup: %.1fs' % (time.time() - t0))

t0 = time.time()
Kva = np.zeros((len(va_ids), 805))
for r, u in enumerate(va_ids):
    Kva[r] = np.log1p(ret.knn_row(u, K=50, power=2.0))
print('knn: %.1fs' % (time.time() - t0))

print('纯查找:            F1@5=%.5f' % hits_from_top(f1_topk(Lva), va_truth))
print('纯kNN:            F1@5=%.5f' % hits_from_top(f1_topk(Kva), va_truth))
print('MLP+查找(w=1):     F1@5=%.5f' % hits_from_top(f1_topk(Sva + Lva), va_truth))
print('MLP+查找+kNN:      F1@5=%.5f' % hits_from_top(f1_topk(Sva + Lva + Kva), va_truth))

# ---------- 网格搜索 ----------
a_base = n_vec / (n_vec + 1.0)  # tau=1 的收缩系数
best = (0, None)
for wl in [0.25, 0.5, 1.0, 2.0, 4.0]:
    for tau in [0.5, 1.0, 2.0, 5.0]:
        a = n_vec / (n_vec + tau)
        for wk in [0.0, 0.25, 0.5, 1.0]:
            S = Sva + (a * wl)[:, None] * Lva + wk * Kva
            f1 = hits_from_top(f1_topk(S), va_truth)
            if f1 > best[0]:
                best = (f1, (wl, tau, wk))
print(f'网格最优: F1@5={best[0]:.5f}  (w_lookup={best[1][0]}, tau={best[1][1]}, w_knn={best[1][2]})')

# 最优配置的分解
wl, tau, wk = best[1]
a = n_vec / (n_vec + tau)
S = Sva + (a * wl)[:, None] * Lva + wk * Kva
top = f1_topk(S)
hit = np.take_along_axis(va_truth, top, 1).sum(1)
g = va_truth.sum(1)
f1_rec = 2 * hit / (5 + g)
has_match = n_vec > 0
print('融合后: 精确匹配部分=%.5f (n=%d), 回退部分=%.5f (n=%d)' % (
    f1_rec[has_match].mean(), has_match.sum(), f1_rec[~has_match].mean(), (~has_match).sum()))
