"""实验4: NMF方剂模式 + 共现提升重排, 在最优融合基础上叠加。

NMF: Y(27012-ish x 805) -> W(patterns x herbs), 记录编码H。
用MLP(或多热LR)预测 P(pattern|symptoms), 得分 = Σ_c P(c)*log(W[c]) 之类。
作为第三个信号加入融合。另外测试 item-item lift 重排。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import (MLP, bge_mean, f1_topk, hits_from_top, load_all, make_split,
                       multihot, predict, train_mlp)
from sklearn.decomposition import NMF

CACHE = Path(__file__).resolve().parent / 'cache'
SEED, RATIO = 2026, 0.1

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0
Sva = np.load(CACHE / f'Sva_seed{SEED}_ep80.npy')
z = np.load(CACHE / f'retr_seed{SEED}_{RATIO}.npz')
L_log, Kva, n_vec = z['L_log'], z['Kva'], z['n_vec']
K_log = np.log1p(np.maximum(Kva, 0))
WL, TAU, WK = 8.0, 0.05, 0.75
a = (n_vec / (n_vec + TAU))[:, None] * WL
S_base = Sva + a * L_log + WK * K_log
print('当前最优融合: F1@5=%.5f' % hits_from_top(f1_topk(S_base), va_truth))

# ---------- NMF方剂模式 ----------
t0 = time.time()
Ytr = np.zeros((len(tr_ids), 805), dtype=np.float32)
for r, u in enumerate(tr_ids):
    Ytr[r, list(labels[u])] = 1.0
K_PAT = 64
nmf = NMF(n_components=K_PAT, init='nndsvda', random_state=SEED, max_iter=400)
H = nmf.fit_transform(Ytr)          # [n_train, K_PAT]
Wp = nmf.components_                # [K_PAT, 805]
print('NMF: %.0fs, 重建误差=%.4f' % (time.time() - t0, nmf.reconstruction_err_))

# 用与MLP相同的输入训练 pattern 分类器 (软标签 = H行归一化)
MH_tr, MH_va = multihot(features, tr_ids), multihot(features, va_ids)
BG_tr, BG_va = bge_mean(features, tr_ids, sym_bge), bge_mean(features, va_ids, sym_bge)
Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)

import torch
torch.manual_seed(SEED)
Pnet = MLP(Xtr.shape[1], hidden=(512, 256), dropout=(0.3, 0.2), num_herb=K_PAT)
opt = torch.optim.AdamW(Pnet.parameters(), lr=1e-3, weight_decay=1e-5)
T = torch.from_numpy(H / np.maximum(H.sum(1, keepdims=True), 1e-9))
loss_fn = torch.nn.KLDivLoss(reduction='batchmean')
Xtr_t, Xva_t = torch.from_numpy(Xtr), torch.from_numpy(Xva)
rng = np.random.default_rng(SEED)
n = Xtr.shape[0]
for ep in range(1, 41):
    Pnet.train()
    perm = rng.permutation(n)
    for s in range(0, n, 256):
        b = perm[s:s + 256]
        logp = torch.log_softmax(Pnet(Xtr_t[b]), dim=1)
        loss = loss_fn(logp, T[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
Pnet.eval()
with torch.no_grad():
    Pv = torch.softmax(Pnet(Xva_t), dim=1).numpy()
Wl = np.log(Wp + 0.05)
S_nmf = Pv @ Wl
print('纯NMF模式: F1@5=%.5f' % hits_from_top(f1_topk(S_nmf), va_truth))

for wn in [0.05, 0.1, 0.2, 0.4, 0.8]:
    f1 = hits_from_top(f1_topk(S_base + wn * S_nmf), va_truth)
    print('融合+NMF(wn=%.2f): F1@5=%.5f' % (wn, f1))

# ---------- item-item lift 重排 ----------
t0 = time.time()
df = Ytr.sum(0)                      # 每药出现记录数
co = Ytr.T @ Ytr                     # 共现计数
np.fill_diagonal(co, 0)
lift = co / (df[:, None] * df[None, :] / len(Ytr) + 1e-9)
lift = np.log(np.maximum(lift, 1e-3))
topM = f1_topk(S_base, k=10)
mask = np.zeros_like(S_base, dtype=bool)
np.put_along_axis(mask, topM, True, axis=1)
seed_scores = np.where(mask, S_base, 0.0)
boost = seed_scores @ lift.T                    # [N,805]: 每个药j从topM种子获得的lift加权和
boost = boost / (seed_scores.sum(1, keepdims=True) + 1e-9)
for b in [0.2, 0.4, 0.8, 1.6]:
    f1 = hits_from_top(f1_topk(S_base + b * boost), va_truth)
    print('融合+lift重排(b=%.1f): F1@5=%.5f' % (b, f1))
print('lift构建: %.0fs' % (time.time() - t0))
