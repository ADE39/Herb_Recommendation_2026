"""实验15: 换切分点(75%)的稳健性检验。

在 cut=75% 的后缀划分上重新训练模型, 分别评估:
(a) exp9参数(随机协议调的, 计数重)
(b) exp14参数(80%后缀调的, 计数轻)
(c) 在75%后缀上重新调参
若(b)在(c)附近且明显好于(a), 则降计数权重的结论稳健。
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

from data import load_data
from framework import (bge_mean, f1_topk, hits_from_top, load_all, multihot,
                       predict, train_mlp)
from solution import Retrieval

CACHE = Path(__file__).resolve().parent / 'cache'
TAG = 'suffix75'

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
CUT = int(len(all_train) * 0.75)
train_ids, val_ids = all_train[:CUT], all_train[CUT:]
va_truth = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    va_truth[r, list(labels[u])] = 1.0
print(f'75%后缀划分: train={len(train_ids)}, val={len(val_ids)}', flush=True)

MH_tr, MH_va = multihot(features, train_ids), multihot(features, val_ids)
BG_tr, BG_va = bge_mean(features, train_ids, sym_bge), bge_mean(features, val_ids, sym_bge)
Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)

for name, sdp, sd in [('mlp', 0.0, 2026), ('symdrop15', 0.15, 11), ('symdrop30', 0.3, 12)]:
    f_cache = CACHE / f'{name}_{TAG}.npy'
    if f_cache.exists():
        continue
    t0 = time.time()
    model, f1, ep = train_mlp(Xtr, [labels[u] for u in train_ids], Xva, va_truth,
                              seed=sd, verbose=False, epochs=80,
                              hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3,
                              sym_dropout=sdp)
    np.save(f_cache, predict(model, Xva))
    print(f'{name}: F1={f1:.5f} ({time.time()-t0:.0f}s)', flush=True)

f_cache = CACHE / f'retr_{TAG}.npz'
if not f_cache.exists():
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
z = np.load(f_cache)
L_log, n_vec = z['L_log'], z['n_vec']
Kmats = {'K50_p2.0_idf1': z['K50p2'], 'K50_p3.0_idf1': z['K50p3'], 'K100_p2.0_idf1': z['K100p2']}
models = {m: np.load(CACHE / f'{m}_{TAG}.npy') for m in ['mlp', 'symdrop15', 'symdrop30']}
bands = [(n_vec == 0, 'fallback'), (n_vec == 1, 'n=1'),
         ((n_vec >= 2) & (n_vec <= 3), 'n=2-3'), (n_vec >= 4, 'n>=4')]
print('分段: fallback=%.3f(%d) n1=%d n23=%d n4=%d' % (
    (n_vec == 0).mean(), (n_vec == 0).sum(), bands[1][0].sum(), bands[2][0].sum(), bands[3][0].sum()), flush=True)

def to_spec(lst):
    return [(c['model'], c['wl'], c['tau'], c['wk'], c['knn']) for c in lst]

def f1_piecewise(spec):
    S = np.zeros_like(L_log)
    for (sel, _n), (mk, wl, tau, wk, kk) in zip(bands, spec):
        a = (n_vec / (n_vec + tau)) * wl
        S[sel] = models[mk][sel] + (a[sel])[:, None] * L_log[sel] + wk * Kmats[kk][sel]
    return hits_from_top(f1_topk(S), va_truth)

exp9 = to_spec(json.load(open(Path(__file__).resolve().parent / 'params.json', encoding='utf-8'))['bands'])
suff = to_spec(json.load(open(Path(__file__).resolve().parent / 'params_suffix.json', encoding='utf-8'))['bands'])
print('(a) exp9参数(计数重):    F1=%.5f' % f1_piecewise(exp9), flush=True)
print('(b) 80%%后缀参数(计数轻): F1=%.5f' % f1_piecewise(suff), flush=True)

mgrid = ['mlp', 'symdrop15', 'symdrop30']
kkeys = list(Kmats)
wgrid = [(wl, tau, wk) for wl in [1, 2, 4, 8, 16] for tau in [0.05, 0.5, 2.0, 5.0]
         for wk in [0.0, 0.5, 0.75, 1.0, 1.5]]
DEFAULT = ('mlp', 1, 0.5, 1.0, 'K50_p3.0_idf1')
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
    print(f'(c) {bname}: {best_b[1]} -> {best_b[0]:.5f}', flush=True)
print('(c) 75%后缀重调参: F1=%.5f' % f1_piecewise(spec), flush=True)
json.dump({'bands': [{'model': c[0], 'wl': c[1], 'tau': c[2], 'wk': c[3], 'knn': c[4]}
                     for c in spec]},
          open(Path(__file__).resolve().parent / f'params_{TAG}.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
