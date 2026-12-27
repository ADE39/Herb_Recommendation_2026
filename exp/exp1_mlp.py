"""实验1: MLP(multi-hot±BGE均值) 单模型基线对比。"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import (bge_mean, f1_topk, hits_from_top, load_all, make_split,
                       multihot, predict, train_mlp)

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=2026, ratio=0.1)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0

MH_tr, MH_va = multihot(features, tr_ids), multihot(features, va_ids)
BG_tr, BG_va = bge_mean(features, tr_ids, sym_bge), bge_mean(features, va_ids, sym_bge)
Ytr_idx = [labels[u] for u in tr_ids]

runs = [
    ('mlp_mh', np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1),
     dict(hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3, epochs=80, pos_weight=None)),
    ('mlp_mh_only', MH_tr, MH_va,
     dict(hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3, epochs=80, pos_weight=None)),
    ('mlp_mh_posw', np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1),
     dict(hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3, epochs=80, pos_weight=4.0)),
    ('mlp_big', np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1),
     dict(hidden=(2048, 1024), dropout=(0.4, 0.3), lr=1e-3, epochs=80, pos_weight=None)),
]

name = sys.argv[1] if len(sys.argv) > 1 else None
for rname, Xtr, Xva, cfg in runs:
    if name and rname != name:
        continue
    t0 = time.time()
    print(f'=== {rname} ===', flush=True)
    model, f1, ep = train_mlp(Xtr, Ytr_idx, Xva, va_truth, seed=2026, **cfg)
    S = predict(model, Xva)
    print(f'{rname}: best val F1@5={f1:.5f} @ep{ep}  ({time.time()-t0:.0f}s)', flush=True)
