"""5折"新方子协议"评估底座: 每折缓存模型分数与检索信号。

用法: python exp/build_folds.py --fold k [--threads 4]
划分: 训练集随机置换后按 k::5 取验证记录(5折互不重叠), 其余80%训练。
每折缓存: 新方子掩码/近重复度、组合计数、kNN(按记录 & 近重复只投一票)、
          模型分数(mlp / symdrop30 / symdrop15, 固定60轮, 不做验证集早停)。
"""
import argparse
import random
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

from framework import bge_mean, load_all, multihot
from novelkit import knn_matrix, lookup_counts, novel_max_jaccard

CACHE = Path(__file__).resolve().parent / 'cache'
MODELS = [('mlp', 0.0, 2026), ('symdrop30', 0.3, 12), ('symdrop15', 0.15, 11)]


def train_fixed(Xtr, Ytr, seed, epochs=60, symdrop=0.0, bs=256, lr=1e-3):
    """与solution.train_net相同的训练流程(固定轮数, 无验证集选择)。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 1024), nn.GELU(), nn.Dropout(0.3),
                          nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.2),
                          nn.Linear(512, Ytr.shape[1]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    rng = np.random.default_rng(seed)
    n = Xtr.shape[0]
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            Xb = Xt[b]
            if symdrop > 0:
                act = Xb[:, :390] > 0
                drop = act & (torch.rand_like(Xb[:, :390]) < symdrop)
                Xb = Xb.clone()
                Xb[:, :390][drop] = 0
            loss = loss_fn(model(Xb), Yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    k = args.fold
    features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
    all_train = sorted(labels)
    perm = np.random.default_rng(2026).permutation(len(all_train))
    val_ids = sorted(all_train[i] for i in perm[k::5])
    pos = set(val_ids)
    train_ids = [u for u in all_train if u not in pos]
    t0 = time.time()
    out = {'val_ids': np.array(val_ids, dtype=np.int64)}
    print(f'fold{k}: train={len(train_ids)} val={len(val_ids)}', flush=True)

    Ytr = np.zeros((len(train_ids), 805), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Ytr[r, sorted(labels[u])] = 1.0
    Xtr = np.concatenate([multihot(features, train_ids), bge_mean(features, train_ids, sym_bge)], 1)
    Xva = np.concatenate([multihot(features, val_ids), bge_mean(features, val_ids, sym_bge)], 1)
    for name, p, seed in MODELS:
        model = train_fixed(Xtr, Ytr, seed, symdrop=p)
        model.eval()
        with torch.no_grad():
            out[f'model_{name}'] = np.concatenate([model(torch.from_numpy(Xva[s:s + 4096])).numpy()
                                                   for s in range(0, len(val_ids), 4096)]).astype(np.float32)
        print(f'  模型 {name} 完成 ({time.time() - t0:.0f}s)', flush=True)

    out['mx'] = novel_max_jaccard(features, labels, train_ids, val_ids)
    C, nv = lookup_counts(features, labels, train_ids, val_ids, 'record')
    out['L_log'] = np.log1p(C).astype(np.float32)
    out['nv'] = nv
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, sorted(labels[u])] = 1.0
    out['Y'] = Y
    VAR = ((50, 3.0), (50, 2.0), (100, 2.0))
    for tag, dd in [('rec', None), ('dd', 'near')]:
        raw = knn_matrix(features, labels, train_ids, val_ids, VAR, dedup=dd, log=None)
        for v, x in raw.items():
            out[f'knn{tag}_{v[0]}_{v[1]:g}'] = np.log1p(np.maximum(x, 0)).astype(np.float32)
        print(f'  kNN {tag} 完成 ({time.time() - t0:.0f}s)', flush=True)
    np.savez(CACHE / f'fold{k}.npz', **out)
    print(f'fold{k}: 新方子验证记录 {(out["mx"] < 0.5).sum()} 条, 缓存已写入 ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
