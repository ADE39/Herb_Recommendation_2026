"""实验7: SymDropout变体训练, 缓存val分数。等exp5的ensemble结束后一起评估。"""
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
Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)
Ytr_idx = [labels[u] for u in tr_ids]

for p in [0.15, 0.3]:
    f_cache = CACHE / f'mlp_symdrop{p}_val.npy'
    if f_cache.exists():
        print(f'symdrop{p} 已缓存', flush=True)
        continue
    t0 = time.time()
    model, f1, ep = train_mlp(Xtr, Ytr_idx, Xva, va_truth, seed=11, verbose=False,
                              epochs=EPOCHS, hidden=(1024, 512), dropout=(0.3, 0.2),
                              lr=1e-3, sym_dropout=p)
    S = predict(model, Xva)
    np.save(f_cache, S)
    print(f'mlp_symdrop{p}: best val F1@5={f1:.5f} @ep{ep} ({time.time()-t0:.0f}s)', flush=True)
    # 回退记录专项
    z = np.load(CACHE / f'retr_seed{SEED}_{RATIO}.npz')
    fb = z['n_vec'] == 0
    tf = f1_topk(S[fb])
    print(f'  回退记录上: F1@5={hits_from_top(tf, va_truth[fb]):.5f}', flush=True)
