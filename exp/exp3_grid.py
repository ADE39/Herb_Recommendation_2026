"""实验3: 扩展融合网格 + kNN变体。复用exp2缓存的模型分数。

融合: S = S_model + a(n)*wl*T(L) + wk*K
a(n) = n/(n+tau); T = log1p/sqrt/raw; K为kNN投票log1p。
缓存: cache/retr_seed{SEED}_{ratio}.npz = {Lva矩阵, Kva矩阵, n_vec, va_ids}
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import Retrieval, f1_topk, hits_from_top, load_all, make_split

CACHE = Path(__file__).resolve().parent / 'cache'
SEED, RATIO = 2026, 0.1

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0
Sva = np.load(CACHE / f'Sva_seed{SEED}_ep80.npy')
print('纯MLP: F1@5=%.5f' % hits_from_top(f1_topk(Sva), va_truth))

cache_f = CACHE / f'retr_seed{SEED}_{RATIO}.npz'
if cache_f.exists():
    z = np.load(cache_f)
    L_log, L_sqrt, Kva, n_vec = z['L_log'], z['L_sqrt'], z['Kva'], z['n_vec']
    print('加载缓存检索信号')
else:
    t0 = time.time()
    ret = Retrieval(features, labels, tr_ids)
    N = len(va_ids)
    L_log = np.zeros((N, 805)); L_sqrt = np.zeros((N, 805)); Kva = np.zeros((N, 805))
    n_vec = np.zeros(N)
    for r, u in enumerate(va_ids):
        row = ret.lookup_row(u)
        if row is not None:
            L_log[r] = np.log1p(row); L_sqrt[r] = np.sqrt(row)
            n_vec[r] = ret.group_n[ret.key(u)]
        Kva[r] = ret.knn_row(u, K=50, power=2.0)
    np.savez_compressed(cache_f, L_log=L_log, L_sqrt=L_sqrt, Kva=Kva, n_vec=n_vec)
    print('检索信号构建: %.0fs' % (time.time() - t0))

L_raw = np.expm1(np.maximum(L_log, 0))  # 恢复原始计数
L_variants = {'log1p': L_log, 'sqrt': L_sqrt, 'raw': L_raw}
K_log = np.log1p(np.maximum(Kva, 0))

print('纯查找(log):  F1@5=%.5f' % hits_from_top(f1_topk(L_log), va_truth))
print('纯kNN(log):   F1@5=%.5f' % hits_from_top(f1_topk(K_log), va_truth))

# ---------- 扩展网格 ----------
best = (0, None)
for tname, L in L_variants.items():
    for wl in [2, 4, 8, 16, 32]:
        for tau in [0.1, 0.25, 0.5, 1.0, 2.0]:
            a = (n_vec / (n_vec + tau))[:, None] * wl
            base = Sva + a * L
            for wk in [0.0, 0.25, 0.5, 0.75, 1.0]:
                f1 = hits_from_top(f1_topk(base + wk * K_log), va_truth)
                if f1 > best[0]:
                    best = (f1, (tname, wl, tau, wk))
print(f'网格最优: F1@5={best[0]:.5f}  T={best[1][0]}, wl={best[1][1]}, tau={best[1][2]}, wk={best[1][3]}')

# 最优附近细搜
tname, wl0, tau0, wk0 = best[1]
L = L_variants[tname]
fine = (0, None)
for wl in np.arange(max(0.5, wl0 / 2), wl0 * 2 + 0.1, wl0 / 4):
    for tau in np.arange(max(0.05, tau0 / 2), tau0 * 2 + 0.01, tau0 / 4):
        a = (n_vec / (n_vec + tau))[:, None] * wl
        for wk in np.arange(max(0.0, wk0 - 0.25), wk0 + 0.3, 0.125):
            f1 = hits_from_top(f1_topk(Sva + a * L + wk * K_log), va_truth)
            if f1 > fine[0]:
                fine = (f1, (float(wl), float(tau), float(wk)))
print(f'细搜最优: F1@5={fine[0]:.5f}  wl={fine[1][0]:.2f}, tau={fine[1][1]:.3f}, wk={fine[1][2]:.3f}')

# 分解
wl, tau, wk = fine[1]
a = (n_vec / (n_vec + tau))[:, None] * wl
S = Sva + a * L + wk * K_log
top = f1_topk(S)
f1_rec = 2 * np.take_along_axis(va_truth, top, 1).sum(1) / (5 + va_truth.sum(1))
m = n_vec > 0
print('精确匹配部分=%.5f (n=%d)  回退部分=%.5f (n=%d)' % (
    f1_rec[m].mean(), m.sum(), f1_rec[~m].mean(), (~m).sum()))
