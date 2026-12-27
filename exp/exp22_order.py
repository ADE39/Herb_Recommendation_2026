"""实验22: 症状原始顺序(主症信息)作为模型特征, 后缀80协议。

发现: symptom_ids保留了医案原文顺序(非ID序/名称序), 首位多为主症/病名
(小便不利在多症状记录中100%居首)。此前模型均按集合处理。
变体:
  V1: 基础(multi-hot+BGE均值) + 首症状one-hot(390)
  V2: 基础 + 首症状BGE向量(512)
  V3: 基础 + 位置加权multi-hot(0.8^pos) + 首症状BGE
对照: mlp(集合版) suffix80 = 0.23320
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import (bge_mean, f1_topk, hits_from_top, load_all, multihot,
                       predict, train_mlp)

CACHE = Path(__file__).resolve().parent / 'cache'
TAG = 'suffix'
NUM_HERB = 805

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
train_ids, val_ids = all_train[:cut], all_train[cut:]
va_truth = np.zeros((len(val_ids), NUM_HERB), dtype=np.float32)
for r, u in enumerate(val_ids):
    va_truth[r, list(labels[u])] = 1.0


def first_onehot(ids):
    X = np.zeros((len(ids), 390), dtype=np.float32)
    for r, u in enumerate(ids):
        X[r, features[u][0]] = 1.0
    return X


def first_bge(ids):
    return np.stack([sym_bge[features[u][0]] for u in ids]).astype(np.float32)


def pos_weighted(ids, decay=0.8):
    X = np.zeros((len(ids), 390), dtype=np.float32)
    for r, u in enumerate(ids):
        X[r, features[u]] = decay ** np.arange(len(features[u]))
    return X


base_tr = [multihot(features, train_ids), bge_mean(features, train_ids, sym_bge)]
base_va = [multihot(features, val_ids), bge_mean(features, val_ids, sym_bge)]
VARIANTS = {
    'ord_v1': (base_tr + [first_onehot(train_ids)], base_va + [first_onehot(val_ids)]),
    'ord_v2': (base_tr + [first_bge(train_ids)], base_va + [first_bge(val_ids)]),
    'ord_v3': (base_tr + [pos_weighted(train_ids), first_bge(train_ids)],
               base_va + [pos_weighted(val_ids), first_bge(val_ids)]),
}
Ytr_idx = [labels[u] for u in train_ids]
S_ref = np.load(CACHE / f'mlp_{TAG}.npy')
print('对照 mlp(集合版): F1=%.5f' % hits_from_top(f1_topk(S_ref), va_truth), flush=True)

for name, (Xtr_parts, Xva_parts) in VARIANTS.items():
    f_cache = CACHE / f'{name}_{TAG}.npy'
    if f_cache.exists():
        S = np.load(f_cache)
        print(f'{name} 已缓存: F1={hits_from_top(f1_topk(S), va_truth):.5f}', flush=True)
        continue
    t0 = time.time()
    Xtr, Xva = np.concatenate(Xtr_parts, 1), np.concatenate(Xva_parts, 1)
    model, f1, ep = train_mlp(Xtr, Ytr_idx, Xva, va_truth, seed=2026, verbose=False,
                              epochs=80, hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3)
    S = predict(model, Xva)
    np.save(f_cache, S)
    # 分段诊断
    z = np.load(CACHE / f'retr_{TAG}.npz')
    nv = z['n_vec']
    fb = nv == 0
    f_fb = hits_from_top(f1_topk(S[fb]), va_truth[fb])
    f_fb_ref = hits_from_top(f1_topk(S_ref[fb]), va_truth[fb])
    print(f'{name}: F1={f1:.5f} @ep{ep} | 回退段 {f_fb:.5f} (对照 {f_fb_ref:.5f}) | {time.time()-t0:.0f}s',
          flush=True)
