"""实验24: 语义kNN(BGE症状质心) 在后缀80协议下重测 + 顺序感知kNN。

动机: exp6在随机协议下无增益, 但语义相似度基于症状名称, 不依赖文档风格,
理论上跨文档漂移更小; 随机协议已被证明不可信, 需在后缀协议复测。
另测: 首症状(主症)在IDF-Jaccard中加权。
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
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
prefix, val_ids = all_train[:cut], all_train[cut:]
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
Ytr = np.zeros((len(prefix), 805), dtype=np.float32)
for r, u in enumerate(prefix):
    Ytr[r, list(labels[u])] = 1.0
z = np.load(CACHE / 'retr_suffix.npz')
nv = z['n_vec']
L = z['L_log'].astype(np.float32)
K50P3 = np.log1p(np.maximum(z['K50p3'], 0)).astype(np.float32)
M = {m: np.load(CACHE / f'{m}_suffix.npy').astype(np.float32) for m in ['mlp', 'symdrop30']}
# 线上0.191配置
S = np.zeros_like(L)
cfg = [(nv == 0, 'mlp', 1.0, 0.05, 1.5, K50P3), (nv == 1, 'mlp', 1.0, 0.5, 1.5, K50P3),
       ((nv >= 2) & (nv <= 3), 'symdrop30', 2.0, 5.0, 1.0, np.log1p(np.maximum(z['K50p2'], 0)).astype(np.float32)),
       (nv >= 4, 'symdrop30', 1.0, 5.0, 1.0, np.log1p(np.maximum(z['K100p2'], 0)).astype(np.float32))]
for sel, m, wl, tau, wk, km in cfg:
    a = (nv / (nv + tau)) * wl
    S[sel] = M[m][sel] + (a[sel])[:, None] * L[sel] + wk * km[sel]
f0 = hits_from_top(f1_topk(S), Y)
fb = nv == 0
print('线上0.191配置: 总体=%.5f 回退段=%.5f' % (f0, hits_from_top(f1_topk(S[fb]), Y[fb])), flush=True)

CB = sym_bge / np.linalg.norm(sym_bge, axis=1, keepdims=True)
C_tr = np.stack([CB[features[u]].mean(0) for u in prefix]); C_tr /= np.linalg.norm(C_tr, axis=1, keepdims=True)
C_va = np.stack([CB[features[u]].mean(0) for u in val_ids]); C_va /= np.linalg.norm(C_va, axis=1, keepdims=True)
sims = C_va @ C_tr.T                                    # [N_va, N_tr]
print('语义相似度: mean=%.3f min=%.3f max=%.3f' % (sims.mean(), sims.min(), sims.max()), flush=True)

KN = 50
idx = np.argpartition(-sims, KN - 1, axis=1)[:, :KN]
sv = np.take_along_axis(sims, idx, 1)
base = sv.mean(1, keepdims=True)
best = (f0, None)
for beta in [5, 10, 20, 40, 80]:
    w = np.exp(beta * (sv - base)); w /= w.sum(1, keepdims=True)
    V = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r in range(len(val_ids)):
        V[r] = w[r] @ Ytr[idx[r]]
    SK = np.log1p(V * 50)
    f_pure = hits_from_top(f1_topk(SK), Y)
    f_pure_fb = hits_from_top(f1_topk(SK[fb]), Y[fb])
    line = 'beta=%-3d 纯语义kNN=%.5f (回退段%.5f) |' % (beta, f_pure, f_pure_fb)
    for ws in [0.25, 0.5, 1.0, 2.0]:
        f = hits_from_top(f1_topk(S + ws * SK), Y)
        line += ' w%.2g:%+.5f' % (ws, f - f0)
        if f > best[0]:
            best = (f, ('all', beta, ws))
    # 仅回退段加
    for ws in [0.5, 1.0, 2.0, 4.0]:
        St = S.copy(); St[fb] += ws * SK[fb]
        f = hits_from_top(f1_topk(St), Y)
        if f > best[0]:
            best = (f, ('fallback', beta, ws))
    print(line, flush=True)
print('最优: %.5f (%+.5f) %s' % (best[0], best[0] - f0, best[1]))
