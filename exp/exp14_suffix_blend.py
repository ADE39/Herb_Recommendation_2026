"""实验14: 完整分段融合方案在后缀划分协议下的评估 (平台真实预期)。

1. 后缀80%训练 mlp/symdrop15/symdrop30
2. 检索统计 + kNN (复用solution.py的快速实现)
3. exp9参数直接迁移 vs 在后缀协议上重新调参
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

import torch
from collections import defaultdict

from data import load_data
from framework import (bge_mean, f1_topk, hits_from_top, load_all, multihot,
                       predict, train_mlp)
from solution import Retrieval

CACHE = Path(__file__).resolve().parent / 'cache'
TAG = 'suffix'

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
CUT = int(len(all_train) * 0.8)
train_ids, val_ids = all_train[:CUT], all_train[CUT:]
va_truth = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    va_truth[r, list(labels[u])] = 1.0
print(f'后缀划分: train={len(train_ids)}, val={len(val_ids)}', flush=True)

MH_tr, MH_va = multihot(features, train_ids), multihot(features, val_ids)
BG_tr, BG_va = bge_mean(features, train_ids, sym_bge), bge_mean(features, val_ids, sym_bge)
Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)
Ytr_idx = [labels[u] for u in train_ids]

for name, sdp, sd in [('mlp', 0.0, 2026), ('symdrop15', 0.15, 11), ('symdrop30', 0.3, 12)]:
    f_cache = CACHE / f'{name}_{TAG}.npy'
    if f_cache.exists():
        print(f'{name} 已缓存', flush=True)
        continue
    t0 = time.time()
    model, f1, ep = train_mlp(Xtr, Ytr_idx, Xva, va_truth, seed=sd, verbose=False,
                              epochs=80, hidden=(1024, 512), dropout=(0.3, 0.2),
                              lr=1e-3, sym_dropout=sdp)
    np.save(f_cache, predict(model, Xva))
    print(f'{name}: val F1@5={f1:.5f} @ep{ep} ({time.time()-t0:.0f}s)', flush=True)

# 检索统计(快速实现)
f_cache = CACHE / f'retr_{TAG}.npz'
if not f_cache.exists():
    t0 = time.time()
    ret = Retrieval(features, labels, train_ids)
    N = len(val_ids)
    L_log = np.zeros((N, 805)); n_vec = np.zeros(N, dtype=np.int64)
    Km = {k: np.zeros((N, 805)) for k in ['K50p2', 'K50p3', 'K100p2']}
    for r, u in enumerate(val_ids):
        row, n = ret.lookup_row(u)
        L_log[r] = np.log1p(row) if n else 0
        n_vec[r] = n
        Km['K50p2'][r] = ret.knn_row(u, 50, 2.0)
        Km['K50p3'][r] = ret.knn_row(u, 50, 3.0)
        Km['K100p2'][r] = ret.knn_row(u, 100, 2.0)
    np.savez_compressed(f_cache, L_log=L_log, n_vec=n_vec,
                        K50p2=np.log1p(np.maximum(Km['K50p2'], 0)),
                        K50p3=np.log1p(np.maximum(Km['K50p3'], 0)),
                        K100p2=np.log1p(np.maximum(Km['K100p2'], 0)))
    print(f'检索统计: {time.time()-t0:.0f}s', flush=True)
z = np.load(f_cache)
L_log, n_vec = z['L_log'], z['n_vec']
Kmats = {'K50_p2.0_idf1': z['K50p2'], 'K50_p3.0_idf1': z['K50p3'], 'K100_p2.0_idf1': z['K100p2']}
models = {m: np.load(CACHE / f'{m}_{TAG}.npy') for m in ['mlp', 'symdrop15', 'symdrop30']}

bands = [(n_vec == 0, 'fallback'), (n_vec == 1, 'n=1'),
         ((n_vec >= 2) & (n_vec <= 3), 'n=2-3'), (n_vec >= 4, 'n>=4')]
print('后缀val分段: fallback=%.3f (%d), n=1=%d, n=2-3=%d, n>=4=%d (真实测试: 0.179/301/283/4961)' % (
    (n_vec == 0).mean(), (n_vec == 0).sum(), bands[1][0].sum(), bands[2][0].sum(), bands[3][0].sum()), flush=True)

BAND_CFG = [  # exp9参数 (model, wl, tau, wk, knn)
    ('symdrop30', 4.0, 0.05, 0.5, 'K50_p3.0_idf1'),
    ('symdrop30', 16.0, 0.05, 1.5, 'K100_p2.0_idf1'),
    ('symdrop15', 8.0, 2.0, 0.5, 'K100_p2.0_idf1'),
    ('mlp', 4.0, 2.0, 0.75, 'K50_p2.0_idf1'),
]

def f1_piecewise(spec):
    S = np.zeros_like(L_log)
    for (sel, _n), (mk, wl, tau, wk, kk) in zip(bands, spec):
        a = (n_vec / (n_vec + tau)) * wl
        S[sel] = models[mk][sel] + (a[sel])[:, None] * L_log[sel] + wk * Kmats[kk][sel]
    return hits_from_top(f1_topk(S), va_truth)

f_direct = f1_piecewise(BAND_CFG)
print('exp9参数直接迁移: F1=%.5f' % f_direct, flush=True)
for bi, (sel, nm) in enumerate(bands):
    mk, wl, tau, wk, kk = BAND_CFG[bi]
    a = (n_vec / (n_vec + tau)) * wl
    S_one = np.zeros_like(L_log)
    S_one[sel] = models[mk][sel] + (a[sel])[:, None] * L_log[sel] + wk * Kmats[kk][sel]
    print('  %s: %.5f (n=%d)' % (nm, hits_from_top(f1_topk(S_one[sel]), va_truth[sel]), sel.sum()), flush=True)

# 后缀协议重调参
mgrid = ['mlp', 'symdrop15', 'symdrop30']
kkeys = list(Kmats)
wgrid = [(wl, tau, wk) for wl in [1, 2, 4, 8, 16] for tau in [0.05, 0.5, 2.0, 5.0]
         for wk in [0.0, 0.5, 0.75, 1.0, 1.5]]
DEFAULT = ('mlp', 4.0, 2.0, 0.75, 'K50_p2.0_idf1')
spec = [DEFAULT] * 4
for bi in range(4):
    sel, bname = bands[bi]
    best_b = (0, None)
    for mk in mgrid:
        for kk in kkeys:
            for g in wgrid:
                trial = list(spec)
                trial[bi] = (mk, *g, kk)
                f1 = f1_piecewise(trial)
                if f1 > best_b[0]:
                    best_b = (f1, trial[bi])
    spec[bi] = best_b[1]
    print(f'{bname}: {best_b[1]} -> {best_b[0]:.5f}', flush=True)
print('后缀协议重调参: F1=%.5f' % f1_piecewise(spec), flush=True)
json.dump({'bands': [{'model': c[0], 'wl': c[1], 'tau': c[2], 'wk': c[3], 'knn': c[4]}
                     for c in spec]},
          open(Path(__file__).resolve().parent / f'params_{TAG}.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
