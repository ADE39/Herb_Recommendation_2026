"""实验20: 概率层贝叶斯收缩 p~=(c + a*p_model)/(n + a) vs 分数层线性融合。

预期F1的top-5最优解=边际概率top-5, 因此直接构造更好的边际概率估计。
对照(suffix80): exp19模型多样性融合 = 0.23572。
"""
import sys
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
train_ids, val_ids = all_train[:cut], all_train[cut:]
va_truth = np.zeros((len(val_ids), NUM_HERB), dtype=np.float32)
for r, u in enumerate(val_ids):
    va_truth[r, list(labels[u])] = 1.0

z = np.load(CACHE / f'retr_{TAG}.npz')
L, nv = z['L_log'], z['n_vec']
C = np.expm1(np.maximum(L, 0))                       # 原始计数
KM = {'K50p2': np.log1p(np.maximum(z['K50p2'], 0)),
      'K100p2': np.log1p(np.maximum(z['K100p2'], 0))}
K50P3 = np.log1p(np.maximum(z['K50p3'], 0))
MODELS = {m: np.load(CACHE / f'{m}_{TAG}.npy')
          for m in ['mlp', 'symdrop30', 'hybrid', 'hybrid_sd30', 'deep']}
bands = [(nv == 0, 'fallback'), (nv == 1, 'n=1'),
         ((nv >= 2) & (nv <= 3), 'n=2-3'), (nv >= 4, 'n>=4')]

# exp19 最优分数层融合 (对照 0.23572)
SPEC = [('deep', 0, 0.05, 1.5, 'K50P3'),
        ('deep', 2, 0.05, 1.0, 'K50P3'),
        ('hybrid', 0, 0.05, 2.0, 'K50p2'),
        ('hybrid_sd30', 0.5, 0.05, 1.0, 'K100p2')]
S_blend = np.zeros_like(L)
for (sel, _n), (mk, wl, tau, wk, kk) in zip(bands, SPEC):
    km = K50P3 if kk == 'K50P3' else KM[kk]
    a = (nv / (nv + tau)) * wl
    S_blend[sel] = MODELS[mk][sel] + (a[sel])[:, None] * L[sel] + wk * km[sel]
f0 = hits_from_top(f1_topk(S_blend), va_truth)
print('exp19分数层融合(对照): F1=%.5f' % f0, flush=True)

# 模型概率先验: 用5模型平均的sigmoid
P_avg = np.zeros_like(L)
for mk, S in MODELS.items():
    P_avg += S / len(MODELS)
P_model = 1.0 / (1.0 + np.exp(-np.clip(P_avg, -30, 30)))

def f1_of(P):
    return hits_from_top(f1_topk(np.log(np.maximum(P, 1e-9))), va_truth)

print('纯模型概率(top-5): F1=%.5f' % f1_of(P_model), flush=True)

# 概率层收缩 (仅匹配记录)
best = (0, None)
for alpha in [0.5, 1, 2, 5, 10, 20, 50, 200]:
    P = P_model.copy()
    m = nv > 0
    n = nv[m][:, None]
    P[m] = (C[m] + alpha * P[m]) / (n + alpha)
    f1 = f1_of(P)
    print('收缩 alpha=%-5g: F1=%.5f' % (alpha, f1), flush=True)
    if f1 > best[0]:
        best = (f1, alpha)

# 分段alpha
ab, bb, cb, db = best[1], best[1], best[1], best[1]
spec_a = [1, 2, 5, 10]
P = P_model.copy()
for (sel, _n), al in zip(bands, spec_a):
    m = sel & (nv > 0)
    if m.any():
        n = nv[m][:, None]
        P[m] = (C[m] + al * P[m]) / (n + al)
f1_band = f1_of(P)
print('分段alpha%s: F1=%.5f' % (spec_a, f1_band), flush=True)

# 收缩后与kNN分数再融合
Kp = np.zeros_like(L)
sel_any = nv >= 0
km_all = np.zeros_like(L)
km_all[:] = K50P3
for ws in [0.25, 0.5, 1.0]:
    f1 = hits_from_top(f1_topk(np.log(np.maximum(P, 1e-9)) + ws * K50P3), va_truth)
    print('收缩+K50P3(ws=%.2f): F1=%.5f' % (ws, f1), flush=True)
