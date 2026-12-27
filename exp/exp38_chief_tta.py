"""实验38: 次要症状是信息还是噪声? —— 主症单独输入 / 测试时症状边缘化(TTA)。

新方子总体中34%为多症状记录。若方子主要由主症决定, 次要症状带来的噪声多于信息,
则在预测时对次要症状做边缘化(随机屏蔽后平均)或只用主症, 应优于全量采信。
划分A(随机10%), 仅在新方子验证记录上评估; 多症状子集单独报告。
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import bge_mean, f1_topk, load_all, multihot
import trainlib

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
Ytr = np.zeros((len(train_ids), 805), dtype=np.float32)
for r, u in enumerate(train_ids):
    Ytr[r, list(labels[u])] = 1.0
novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
nsym = np.array([len(features[u]) for u in val_ids])
multi = novel & (nsym >= 2)
X = np.concatenate([multihot(features, train_ids), bge_mean(features, train_ids, sym_bge)], 1)
Xv = np.concatenate([multihot(features, val_ids), bge_mean(features, val_ids, sym_bge)], 1)
model = trainlib.train(X, Ytr, 12, threads=12)
S_full = trainlib.predict(model, Xv)


def f1(S, sel):
    return (2 * np.take_along_axis(Y[sel], f1_topk(S[sel]), 1).sum(1) / (5 + Y[sel].sum(1))).mean()


b_all, b_mul = f1(S_full, novel), f1(S_full, multi)
print('全症状输入: 新方子全体 %.5f | 多症状子集(%d条) %.5f' % (b_all, multi.sum(), b_mul), flush=True)

# (a) 仅主症输入
chief_ids = [[features[u][0]] for u in val_ids]
MHc = np.zeros((len(val_ids), 390), dtype=np.float32)
for r, (u,) in enumerate(chief_ids):
    MHc[r, u] = 1.0
Xc = np.concatenate([MHc, bge_mean({r: v for r, v in enumerate(chief_ids)}, list(range(len(val_ids))), sym_bge)], 1)
S_chief = trainlib.predict(model, Xc)
print('仅主症输入: 新方子全体 %.5f (%+.5f) | 多症状子集 %.5f (%+.5f)' % (
    f1(S_chief, novel), f1(S_chief, novel) - b_all, f1(S_chief, multi), f1(S_chief, multi) - b_mul), flush=True)


def zs(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)


zf, zc = zs(S_full), zs(S_chief)
for lam in [0.25, 0.5, 0.75]:
    S = zf.copy()
    S[multi] = (1 - lam) * zf[multi] + lam * zc[multi]
    print('混合 λ=%.2f(主症权重): 多症状子集 %+.5f | 新方子全体 %+.5f' % (lam, f1(S, multi) - b_mul, f1(S, novel) - b_all), flush=True)

# (b) 测试时症状边缘化: 随机屏蔽部分症状后平均预测
rng = np.random.default_rng(0)
for p in [0.3, 0.5]:
    acc = np.zeros_like(S_full)
    B = 16
    for _ in range(B):
        Xb = Xv.copy()
        for r, u in enumerate(val_ids):
            f = features[u]
            if len(f) > 1:
                keep = np.ones(len(f), dtype=bool)
                keep[1:] = rng.random(len(f) - 1) >= p          # 主症保留, 只随机屏蔽次要症状
                if not keep.any():
                    keep[0] = True
                fk = [s for s, k in zip(f, keep) if k]
                Xb[r, :390] = 0.0
                Xb[r, fk] = 1.0
                Xb[r, 390:] = sym_bge[fk].mean(0)
        acc += zs(trainlib.predict(model, Xb))
    S_tta = acc / B
    print('TTA 屏蔽概率%.1f (%d次平均): 多症状子集 %+.5f | 新方子全体 %+.5f' % (
        p, B, f1(S_tta, multi) - b_mul, f1(S_tta, novel) - b_all), flush=True)
