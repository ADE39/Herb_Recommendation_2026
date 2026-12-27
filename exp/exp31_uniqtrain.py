"""实验31: 协变量偏移修正 —— 用"自身无近重复方子"的训练记录训练模型。

新方子协议: 测试集处方在训练侧无近重复。则训练集中"自身在训练集内无同主症
近重复(J>=0.5)"的记录才是与测试同分布的样本。按保留比例f混入非此类记录:
  f=1 即原始训练集; f=0 即只用无近重复的记录。
在随机划分(seed2026,10%)上训练symdrop30结构模型, 在新方子验证记录上评估。
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from collections import defaultdict
from data import split_train
from framework import (bge_mean, f1_topk, hits_from_top, load_all, multihot,
                       predict, train_mlp)
from novelkit import novel_max_jaccard

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
mx = novel_max_jaccard(features, labels, train_ids, val_ids)
novel = mx < 0.5 - 1e-9


def unique_mask(ids, thr=0.5):
    """训练记录自身在训练集内是否有同主症近重复方子。"""
    n = len(ids)
    pos = {u: i for i, u in enumerate(ids)}
    M = np.zeros((n, 805), dtype=np.float32)
    for i, u in enumerate(ids):
        M[i, list(labels[u])] = 1.0
    gs = M.sum(1)
    by = defaultdict(list)
    for u in ids:
        by[features[u][0]].append(u)
    uniq = np.ones(n, dtype=bool)
    for chief, us in by.items():
        if len(us) < 2:
            continue
        idx = np.array([pos[u] for u in us])
        A = M[idx]
        inter = A @ A.T
        Jm = inter / (gs[idx][:, None] + gs[idx][None, :] - inter)
        np.fill_diagonal(Jm, 0.0)
        uniq[idx[Jm.max(1) >= thr]] = False
    return uniq


t0 = time.time()
uniq = unique_mask(train_ids)
print('训练记录%d条, 其中自身无近重复方子的 %d 条 (%.1f%%)  [%.0fs]' % (
    len(train_ids), uniq.sum(), 100 * uniq.mean(), time.time() - t0), flush=True)

MH = multihot(features, train_ids)
BG = bge_mean(features, train_ids, sym_bge)
X = np.concatenate([MH, BG], 1)
Xva = np.concatenate([multihot(features, val_ids), bge_mean(features, val_ids, sym_bge)], 1)
rng = np.random.default_rng(5)


def f1n(S):
    t = f1_topk(S[novel])
    return (2 * np.take_along_axis(Y[novel], t, 1).sum(1) / (5 + Y[novel].sum(1))).mean()


for f in [1.0, 0.5, 0.25, 0.0]:
    keep = uniq.copy()
    if f > 0:
        keep |= (rng.random(len(train_ids)) < f) & ~uniq
    ids = [u for u, k in zip(train_ids, keep) if k]
    name = f'sd30_uniqmix_{f:g}'
    fc = CACHE / f'{name}_seed2026.npy'
    if not fc.exists():
        t0 = time.time()
        model, _, _ = train_mlp(X[keep], [labels[u] for u in ids], Xva, Y, seed=12, verbose=False,
                                epochs=60, hidden=(1024, 512), dropout=(0.3, 0.2), lr=1e-3, sym_dropout=0.3)
        np.save(fc, predict(model, Xva))
        print('  训练 %s: %d条记录 (%.0fs)' % (name, len(ids), time.time() - t0), flush=True)
    S = np.load(fc).astype(np.float32)
    allf = hits_from_top(f1_topk(S), Y)
    print('f=%-4g 训练记录%5d条 | 新方子验证集F1=%.5f | 全验证集F1=%.5f' % (f, len(ids), f1n(S), allf), flush=True)
