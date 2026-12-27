"""实验19: 用新模型(hybrid/hybrid_sd30/deep)重调后缀80融合参数。

对照: 当前定稿(轻计数, mlp+symdrop30) = 0.23396 (suffix80)。
用法: python exp19_retune.py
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

from framework import f1_topk, hits_from_top, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
TAG = 'suffix'
NUM_HERB = 805

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
val_ids = all_train[cut:]
va_truth = np.zeros((len(val_ids), NUM_HERB), dtype=np.float32)
for r, u in enumerate(val_ids):
    va_truth[r, list(labels[u])] = 1.0

z = np.load(CACHE / f'retr_{TAG}.npz')
L, nv = z['L_log'], z['n_vec']
KM = {50: np.log1p(np.maximum(z['K50p2'], 0)),
      100: np.log1p(np.maximum(z['K100p2'], 0))}
K50P3 = np.log1p(np.maximum(z['K50p3'], 0))
MODELS = {}
for m in ['mlp', 'symdrop30', 'hybrid', 'hybrid_sd30', 'deep']:
    f = CACHE / f'{m}_{TAG}.npy'
    if f.exists():
        MODELS[m] = np.load(f)
print('可用模型:', {k: round(hits_from_top(f1_topk(v), va_truth), 5) for k, v in MODELS.items()}, flush=True)

bands = [(nv == 0, 'fallback'), (nv == 1, 'n=1'),
         ((nv >= 2) & (nv <= 3), 'n=2-3'), (nv >= 4, 'n>=4')]


def f1_piecewise(spec):
    S = np.zeros_like(L)
    for (sel, _n), (mk, wl, tau, wk, K, p3) in zip(bands, spec):
        a = (nv / (nv + tau)) * wl
        km = K50P3 if p3 else KM[K]
        S[sel] = MODELS[mk][sel] + (a[sel])[:, None] * L[sel] + wk * km[sel]
    return hits_from_top(f1_topk(S), va_truth)


CUR = [('mlp', 1.0, 0.05, 1.5, 50, True),
       ('mlp', 1.0, 0.5, 1.5, 50, True),
       ('symdrop30', 2.0, 5.0, 1.0, 50, False),
       ('symdrop30', 1.0, 5.0, 1.0, 100, False)]
print('当前定稿: F1=%.5f' % f1_piecewise(CUR), flush=True)

mgrid = list(MODELS)
wgrid = [(wl, tau, wk) for wl in [0, 0.5, 1, 2, 4] for tau in [0.05, 0.5, 2.0, 5.0]
         for wk in [0.0, 0.75, 1.0, 1.5, 2.0]]
kgrid = [(50, True), (50, False), (100, False)]
spec = list(CUR)
for bi in range(4):
    sel, bname = bands[bi]
    best_b = (0, None)
    for mk in mgrid:
        for K, p3 in kgrid:
            for g in wgrid:
                trial = list(spec)
                trial[bi] = (mk, *g, K, p3)
                f1 = f1_piecewise(trial)
                if f1 > best_b[0]:
                    best_b = (f1, trial[bi])
    spec[bi] = best_b[1]
    print(f'{bname}: {best_b[1]} -> {best_b[0]:.5f}', flush=True)
print('新融合最优: F1=%.5f' % f1_piecewise(spec), flush=True)
json.dump({'bands': [{'model': c[0], 'wl': float(c[1]), 'tau': float(c[2]),
                      'wk': float(c[3]), 'K': int(c[4]), 'p3': bool(c[5])}
                     for c in spec]},
          open(Path(__file__).resolve().parent / 'params_suffix80_v2.json', 'w',
               encoding='utf-8'), ensure_ascii=False, indent=1)
