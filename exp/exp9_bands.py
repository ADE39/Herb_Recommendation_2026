"""实验9: 按段(回退/n=1/n=2-3/n>=4)联合调优 (模型变体, wl, tau, wk, kNN变体)。"""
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
z = np.load(CACHE / f'retr_seed{SEED}_{RATIO}.npz')
L_log, n_vec = z['L_log'], z['n_vec']

ret = Retrieval(features, labels, tr_ids)

for K, pw in [(400, 2.0), (200, 3.0)]:
    key = f'K{K}_p{pw}_idf1'
    f_cache = CACHE / f'knn_{key}_seed{SEED}.npy'
    if not f_cache.exists():
        t0 = time.time()
        M = np.zeros((len(va_ids), 805))
        for r, u in enumerate(va_ids):
            M[r] = ret.knn_row(u, K=K, power=pw, idf_weight=True)
        np.save(f_cache, np.log1p(np.maximum(M, 0)))
        print(f'{key} built ({time.time()-t0:.0f}s)', flush=True)

Kmats = {k: np.load(CACHE / f'knn_{k}_seed{SEED}.npy')
         for k in ['K50_p2.0_idf1', 'K100_p2.0_idf1', 'K200_p2.0_idf1',
                   'K50_p3.0_idf1', 'K400_p2.0_idf1', 'K200_p3.0_idf1']}
models = {
    'mlp': np.load(CACHE / f'Sva_seed{SEED}_ep80.npy'),
    'symdrop15': np.load(CACHE / 'mlp_symdrop0.15_val.npy'),
    'symdrop30': np.load(CACHE / 'mlp_symdrop0.3_val.npy'),
    'ens5': np.load(CACHE / 'Sva_ensemble5.npy'),
}

bands = [(n_vec == 0, 'fallback'), (n_vec == 1, 'n=1'),
         ((n_vec >= 2) & (n_vec <= 3), 'n=2-3'), (n_vec >= 4, 'n>=4')]
DEFAULT = ('mlp', 8.0, 0.05, 0.75, 'K50_p2.0_idf1')

def f1_piecewise(spec):
    S = np.zeros_like(L_log)
    for (sel, _name), cfg in zip(bands, spec):
        mk, wl, tau, wk, kk = cfg
        a = (n_vec / (n_vec + tau))[sel]
        S[sel] = models[mk][sel] + (a * wl)[:, None] * L_log[sel] + wk * Kmats[kk][sel]
    return hits_from_top(f1_topk(S), va_truth)

print('统一配置: F1=%.5f' % f1_piecewise([DEFAULT] * 4), flush=True)

mgrid = ['mlp', 'symdrop15', 'symdrop30', 'ens5']
kkeys = list(Kmats)
wgrid = [(wl, tau, wk) for wl in [4, 8, 16] for tau in [0.05, 0.5, 2.0]
         for wk in [0.0, 0.5, 0.75, 1.0, 1.5]]

spec = [DEFAULT] * 4
for bi in range(4):
    sel, bname = bands[bi]
    best_b = (0, None)
    for mk in mgrid:
        for kk in kkeys:
            for wl, tau, wk in wgrid:
                trial = list(spec)
                trial[bi] = (mk, wl, tau, wk, kk)
                f1 = f1_piecewise(trial)
                if f1 > best_b[0]:
                    best_b = (f1, trial[bi])
    spec[bi] = best_b[1]
    print(f'{bname}: 模型={best_b[1][0]}, wl={best_b[1][1]}, tau={best_b[1][2]}, '
          f'wk={best_b[1][3]}, kNN={best_b[1][4]} -> {best_b[0]:.5f}', flush=True)

print('分段联合最优: F1=%.5f' % f1_piecewise(spec))
