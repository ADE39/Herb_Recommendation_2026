"""实验8: ID-kNN超参网格 + 按组大小分段的融合权重。

kNN变体: K ∈ {30,50,100,200}, power ∈ {1,2,3}, idf ∈ {T,F} → 缓存各Kva。
分段权重: n=1 / n=2-3 / n>=4 / n=0(回退) 各自的 (wl, wk)。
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
z = np.load(CACHE / f'retr_seed{SEED}_{RATIO}.npz')
L_log, n_vec = z['L_log'], z['n_vec']

ret = Retrieval(features, labels, tr_ids)

def knn_matrix(K, power, idf_weight):
    N = len(va_ids)
    M = np.zeros((N, 805))
    for r, u in enumerate(va_ids):
        M[r] = ret.knn_row(u, K=K, power=power, idf_weight=idf_weight)
    return np.log1p(np.maximum(M, 0))

# ---------- kNN变体 ----------
variants = [(50, 2.0, True), (30, 2.0, True), (100, 2.0, True), (200, 2.0, True),
            (50, 1.0, True), (50, 3.0, True), (50, 2.0, False), (100, 1.0, True)]
Kmats = {}
for K, pw, iw in variants:
    key = f'K{K}_p{pw}_idf{int(iw)}'
    f_cache = CACHE / f'knn_{key}_seed{SEED}.npy'
    if f_cache.exists():
        Kmats[key] = np.load(f_cache)
    else:
        Kmats[key] = knn_matrix(K, pw, iw)
        np.save(f_cache, Kmats[key])
    print(f'{key}: 纯kNN F1={hits_from_top(f1_topk(Kmats[key]), va_truth):.5f}', flush=True)

# ---------- 当前kNN(K50,p2,idf)下的分段权重 ----------
K_log = Kmats['K50_p2_idf1']
bands = [(n_vec == 0), (n_vec == 1), (n_vec >= 2) & (n_vec <= 3), (n_vec >= 4)]
band_names = ['fallback', 'n=1', 'n=2-3', 'n>=4']

def f1_piecewise(spec):
    S = Sva.copy()
    for sel, wl, tau, wk in spec:
        a = (n_vec / (n_vec + tau))[sel]
        S[sel] = Sva[sel] + (a * wl)[:, None] * L_log[sel] + wk * K_log[sel]
    return hits_from_top(f1_topk(S), va_truth)

base_spec = [(m, 8.0, 0.05, 0.75) for m in bands]
print('分段(统一参数): F1=%.5f' % f1_piecewise(base_spec))

# 逐段独立网格
grid = [(wl, tau, wk) for wl in [4, 8, 16] for tau in [0.05, 0.5, 2.0] for wk in [0.0, 0.25, 0.5, 0.75, 1.0]]
spec = []
for bi, (sel, bname) in enumerate(zip(bands, band_names)):
    best_b = (0, None)
    for g in grid:
        trial = list(spec) + [(sel, *g)]
        rest = [b for j, b in enumerate(base_spec) if j > bi]
        f1 = f1_piecewise(trial + rest)
        if f1 > best_b[0]:
            best_b = (f1, g)
    spec.append((sel, *best_b[1]))
    print(f'{bname}: wl={best_b[1][0]}, tau={best_b[1][1]}, wk={best_b[1][2]} -> {best_b[0]:.5f}', flush=True)
print('分段最优: F1=%.5f' % f1_piecewise(spec))

# 用最优kNN变体重跑统一网格
best_knn_key = None
best_v = (0, None)
for key, Kmat in Kmats.items():
    for wk in [0.5, 0.75, 1.0]:
        S = Sva + (n_vec / (n_vec + 0.05))[:, None] * 8.0 * L_log + wk * Kmat
        f1 = hits_from_top(f1_topk(S), va_truth)
        if f1 > best_v[0]:
            best_v = (f1, (key, wk))
print(f'kNN变体+统一融合最优: {best_v[1]} -> F1={best_v[0]:.5f}')
