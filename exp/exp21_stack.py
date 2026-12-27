"""实验21: 堆叠(计数向量作输入特征) + 软标签训练, 后缀80协议。

机制: F1@5最优=边际概率top-5; 榜首0.28≈命中1.61/条≈贝叶斯极限。
让模型从输入中读计数特征(匹配组合可学会复制), 未知组合自动走语义泛化。
对照: 轻计数2模型融合=0.23357 (suffix80)。
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import bge_mean, f1_topk, hits_from_top, load_all, multihot
from collections import defaultdict, Counter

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

MH_tr, MH_va = multihot(features, train_ids), multihot(features, val_ids)
BG_tr, BG_va = bge_mean(features, train_ids, sym_bge), bge_mean(features, val_ids, sym_bge)

# 训练记录自身的计数特征(基于suffix80-train组合表)
t0 = time.time()
gcnt, gn = defaultdict(Counter), Counter()
for u in train_ids:
    k = tuple(sorted(features[u]))
    gcnt[k].update(labels[u])
    gn[k] += 1
global_freq = Counter()
for u in train_ids:
    global_freq.update(labels[u])
gf = np.zeros(NUM_HERB)
for i, c in global_freq.items():
    gf[i] = c
Ltr = np.zeros((len(train_ids), NUM_HERB), dtype=np.float32)
for r, u in enumerate(train_ids):
    k = tuple(sorted(features[u]))
    for i, c in gcnt[k].items():
        Ltr[r, i] = np.log1p(c)
z = np.load(CACHE / f'retr_{TAG}.npz')
L_va = z['L_log'].astype(np.float32)                 # val记录的计数特征
print('计数特征构建: %.0fs' % (time.time() - t0), flush=True)

Xtr = np.concatenate([MH_tr, BG_tr, Ltr], 1)
Xva = np.concatenate([MH_va, BG_va, L_va], 1)
Ytr = np.zeros((len(train_ids), NUM_HERB), dtype=np.float32)
for r, u in enumerate(train_ids):
    Ytr[r, list(labels[u])] = 1.0


def run(name, target_fn, epochs=80, hidden=(1024, 512), lr=1e-3):
    f_cache = CACHE / f'{name}_{TAG}.npy'
    if f_cache.exists():
        S = np.load(f_cache)
        print(f'{name} 已缓存: F1={hits_from_top(f1_topk(S), va_truth):.5f}', flush=True)
        return S
    torch.manual_seed(2026)
    np.random.seed(2026)
    T = target_fn()
    T_t = torch.from_numpy(T.astype(np.float32))
    model = nn.Sequential(
        nn.Linear(Xtr.shape[1], hidden[0]), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(hidden[0], hidden[1]), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(hidden[1], NUM_HERB))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    Xtr_t, Xva_t = torch.from_numpy(Xtr), torch.from_numpy(Xva)
    rng = np.random.default_rng(2026)
    n = Xtr.shape[0]
    best_f1, best_state, best_ep, bad = -1, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, 256):
            b = perm[s:s + 256]
            loss = loss_fn(model(Xtr_t[b]), T_t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            f1 = hits_from_top(f1_topk(model(Xva_t).numpy()), va_truth)
        if f1 > best_f1:
            best_f1, best_ep, bad = f1, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 12:
                break
        sched.step()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        S = np.concatenate([model(Xva_t[s:s + 4096]).numpy()
                            for s in range(0, Xva.shape[0], 4096)])
    np.save(f_cache, S)
    print(f'{name}: val F1@5={best_f1:.5f} @ep{best_ep}', flush=True)
    return S


# 变体1: 堆叠(0/1标签, 计数入input)
run('stack', lambda: Ytr)
# 变体2: 软标签(收缩经验分布), 无计数input
def soft_target():
    T = np.zeros((len(train_ids), NUM_HERB), dtype=np.float32)
    gf_n = gf.sum()
    for r, u in enumerate(train_ids):
        k = tuple(sorted(features[u]))
        alpha = 5.0
        n = gn[k]
        T[r] = (np.array([gcnt[k].get(i, 0) for i in range(NUM_HERB)]) + alpha * gf / gf_n) / (n + alpha)
    return T
run('softlabel', soft_target)
# 变体3: 堆叠+软标签
def stack_soft():
    T = np.zeros((len(train_ids), NUM_HERB), dtype=np.float32)
    gf_n = gf.sum()
    for r, u in enumerate(train_ids):
        k = tuple(sorted(features[u]))
        alpha = 5.0
        T[r] = (np.array([gcnt[k].get(i, 0) for i in range(NUM_HERB)]) + alpha * gf / gf_n) / (gn[k] + alpha)
    return T
run('stack_soft', stack_soft)
