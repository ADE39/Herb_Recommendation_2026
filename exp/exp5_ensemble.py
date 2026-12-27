"""实验5: MLP多种子/多配置集成, 缓存各模型val分数。"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import (bge_mean, f1_topk, hits_from_top, load_all, make_split,
                       multihot, predict, train_mlp)

CACHE = Path(__file__).resolve().parent / 'cache'
SEED, RATIO, EPOCHS = 2026, 0.1, 80

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0

MH_tr, MH_va = multihot(features, tr_ids), multihot(features, va_ids)
BG_tr, BG_va = bge_mean(features, tr_ids, sym_bge), bge_mean(features, va_ids, sym_bge)
X_full_tr, X_full_va = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)
Ytr_idx = [labels[u] for u in tr_ids]

runs = []
for sd in [1, 2, 3]:
    runs.append((f'mlp_seed{sd}', X_full_tr, X_full_va, sd,
                 dict(hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3, epochs=EPOCHS)))
runs.append(('mlp_cfg2_s4', MH_tr, MH_va, 4,
             dict(hidden=(768, 384), dropout=(0.25, 0.15), lr=1.5e-3, epochs=EPOCHS)))

for name, Xtr, Xva, sd, cfg in runs:
    f_cache = CACHE / f'{name}_val.npy'
    if f_cache.exists():
        print(f'{name} 已缓存', flush=True)
        continue
    t0 = time.time()
    model, f1, ep = train_mlp(Xtr, Ytr_idx, Xva, va_truth, seed=sd, verbose=False, **cfg)
    S = predict(model, Xva)
    np.save(f_cache, S)
    print(f'{name}: best val F1@5={f1:.5f} @ep{ep} ({time.time()-t0:.0f}s)', flush=True)

# 集成评估
names = ['mlp_seed1', 'mlp_seed2', 'mlp_seed3', 'mlp_cfg2_s4']
mats = [np.load(CACHE / f'{n}_val.npy') for n in names]
mats.append(np.load(CACHE / f'Sva_seed{SEED}_ep80.npy'))  # seed2026 原始
print('成员:', [hits_from_top(f1_topk(m), va_truth) for m in mats])
for k in [2, 3, 4, 5]:
    S = np.mean(mats[:k], axis=0) if k <= 4 else np.mean(mats, axis=0)
    print('集成%d个: F1@5=%.5f' % (k, hits_from_top(f1_topk(S), va_truth)))
np.save(CACHE / 'Sva_ensemble5.npy', np.mean(mats, axis=0))
