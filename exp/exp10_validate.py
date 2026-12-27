"""实验10: 独立验证 (seed=777, ratio=0.2 模拟真实测试的回退比例)。

在全新划分上重新训练MLP/symdrop, 重建检索统计, 然后:
(a) 用exp9在seed2026/0.1上调出的参数直接套用 (检查迁移性)
(b) 在本划分上重新调参 (检查参数稳定性)
参数从 exp/params.json 读取。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import (Retrieval, bge_mean, f1_topk, hits_from_top, load_all,
                       make_split, multihot, predict, train_mlp)

CACHE = Path(__file__).resolve().parent / 'cache'
SEED, RATIO, EPOCHS = 777, 0.2, 80
TAG = f'seed{SEED}_r{RATIO}'

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0

MH_tr, MH_va = multihot(features, tr_ids), multihot(features, va_ids)
BG_tr, BG_va = bge_mean(features, tr_ids, sym_bge), bge_mean(features, va_ids, sym_bge)
Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)
Ytr_idx = [labels[u] for u in tr_ids]

# 训练三个模型
for name, sdp, sd in [('mlp', 0.0, 2026), ('symdrop15', 0.15, 11), ('symdrop30', 0.3, 12)]:
    f_cache = CACHE / f'{name}_{TAG}.npy'
    if f_cache.exists():
        print(f'{name} 已缓存', flush=True)
        continue
    t0 = time.time()
    model, f1, ep = train_mlp(Xtr, Ytr_idx, Xva, va_truth, seed=sd, verbose=False,
                              epochs=EPOCHS, hidden=(1024, 512), dropout=(0.3, 0.2),
                              lr=1e-3, sym_dropout=sdp)
    np.save(f_cache, predict(model, Xva))
    print(f'{name}: val F1@5={f1:.5f} @ep{ep} ({time.time()-t0:.0f}s)', flush=True)

# 检索统计
f_cache = CACHE / f'retr_{TAG}.npz'
if not f_cache.exists():
    t0 = time.time()
    ret = Retrieval(features, labels, tr_ids)
    N = len(va_ids)
    L_log = np.zeros((N, 805)); K200 = np.zeros((N, 805)); K50 = np.zeros((N, 805))
    K100 = np.zeros((N, 805)); K50p3 = np.zeros((N, 805))
    n_vec = np.zeros(N)
    for r, u in enumerate(va_ids):
        row = ret.lookup_row(u)
        if row is not None:
            L_log[r] = np.log1p(row)
            n_vec[r] = ret.group_n[ret.key(u)]
        K200[r] = ret.knn_row(u, K=200, power=2.0)
        K50[r] = ret.knn_row(u, K=50, power=2.0)
        K100[r] = ret.knn_row(u, K=100, power=2.0)
        K50p3[r] = ret.knn_row(u, K=50, power=3.0)
    np.savez_compressed(f_cache, L_log=L_log,
                        K200=np.log1p(np.maximum(K200, 0)),
                        K50=np.log1p(np.maximum(K50, 0)),
                        K100=np.log1p(np.maximum(K100, 0)),
                        K50p3=np.log1p(np.maximum(K50p3, 0)), n_vec=n_vec)
    print(f'检索统计: {time.time()-t0:.0f}s', flush=True)
z = np.load(f_cache)
L_log, n_vec = z['L_log'], z['n_vec']
models = {'mlp': np.load(CACHE / f'mlp_{TAG}.npy'),
          'symdrop15': np.load(CACHE / f'symdrop15_{TAG}.npy'),
          'symdrop30': np.load(CACHE / f'symdrop30_{TAG}.npy')}
Kmats = {'K200_p2.0_idf1': z['K200'], 'K50_p2.0_idf1': z['K50'],
         'K100_p2.0_idf1': z['K100'], 'K50_p3.0_idf1': z['K50p3']}

bands = [(n_vec == 0, 'fallback'), (n_vec == 1, 'n=1'),
         ((n_vec >= 2) & (n_vec <= 3), 'n=2-3'), (n_vec >= 4, 'n>=4')]
print('回退比例: %.3f (n=%d)' % ((n_vec == 0).mean(), (n_vec == 0).sum()), flush=True)

def f1_piecewise(spec):
    S = np.zeros_like(L_log)
    for (sel, _n), cfg in zip(bands, spec):
        mk, wl, tau, wk, kk = cfg
        a = (n_vec / (n_vec + tau))[sel]
        S[sel] = models[mk][sel] + (a * wl)[:, None] * L_log[sel] + wk * Kmats[kk][sel]
    return hits_from_top(f1_topk(S), va_truth)

# (a) 套用 exp9 参数
p = json.load(open(Path(__file__).resolve().parent / 'params.json', encoding='utf-8'))
spec_a = [(c['model'], c['wl'], c['tau'], c['wk'], c['knn']) for c in p['bands']]
print('(a) exp9参数直接迁移: F1=%.5f' % f1_piecewise(spec_a), flush=True)

# (b) 本划分重新调参
mgrid = ['mlp', 'symdrop30']
kkeys = list(Kmats)
wgrid = [(wl, tau, wk) for wl in [4, 8, 16] for tau in [0.05, 0.5, 2.0]
         for wk in [0.0, 0.5, 0.75, 1.0, 1.5]]
DEFAULT = ('mlp', 8.0, 0.05, 0.75, 'K200_p2.0_idf1')
spec_b = [DEFAULT] * 4
for bi in range(4):
    sel, bname = bands[bi]
    best_b = (0, None)
    for mk in mgrid:
        for kk in kkeys:
            for wl, tau, wk in wgrid:
                trial = list(spec_b)
                trial[bi] = (mk, wl, tau, wk, kk)
                f1 = f1_piecewise(trial)
                if f1 > best_b[0]:
                    best_b = (f1, trial[bi])
    spec_b[bi] = best_b[1]
    print(f'(b) {bname}: {best_b[1]} -> {best_b[0]:.5f}', flush=True)
print('(b) 本划分调参: F1=%.5f' % f1_piecewise(spec_b), flush=True)
json.dump({'bands': [{'model': c[0], 'wl': c[1], 'tau': c[2], 'wk': c[3], 'knn': c[4]}
                     for c in spec_b]},
          open(Path(__file__).resolve().parent / f'params_{TAG}.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
