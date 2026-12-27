"""本地实验框架：数据加载、验证划分、检索统计、MLP模型、融合与评估。

全部以 numpy/torch 张量为中心：
- X_multihot[u]: 390维症状multi-hot
- X_bge[u]:     512维症状名称向量平均
- S[u]:         模型/检索输出的805维分数
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import load_data, split_train  # noqa: E402

NUM_HERB = 805
NUM_SYM = 390


def load_all():
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    with np.load(ROOT / 'features' / 'symptom_bge.npz', allow_pickle=False) as z:
        sym_bge = z['vectors'].astype(np.float32)  # [390, 512]
    with np.load(ROOT / 'features' / 'herb_bge.npz', allow_pickle=False) as z:
        herb_bge = z['vectors'].astype(np.float32)  # [805, 512]
    return features, labels, test, herbs, symptoms, sym_bge, herb_bge


def multihot(features, ids):
    X = np.zeros((len(ids), NUM_SYM), dtype=np.float32)
    for r, u in enumerate(ids):
        X[r, features[u]] = 1.0
    return X


def bge_mean(features, ids, sym_bge):
    X = np.zeros((len(ids), sym_bge.shape[1]), dtype=np.float32)
    for r, u in enumerate(ids):
        X[r] = sym_bge[features[u]].mean(axis=0)
    return X


class Retrieval:
    """症状组合的计数统计 + 全局药频 + Jaccard近邻。"""

    def __init__(self, features, labels, train_ids):
        self.features, self.labels = features, labels
        self.group = defaultdict(Counter)   # 症状组合 -> 药计数
        self.group_n = Counter()            # 症状组合 -> 记录数
        for u in train_ids:
            k = self.key(u)
            self.group[k].update(labels[u])
            self.group_n[k] += 1
        self.freq = Counter()
        for u in train_ids:
            self.freq.update(labels[u])
        self.global_rank = np.array([i for i, _ in self.freq.most_common()], dtype=np.int64)
        self.log_freq = np.log1p(np.array([self.freq.get(i, 0) for i in range(NUM_HERB)],
                                          dtype=np.float64))
        # 症状倒排索引
        self.sym2rec = defaultdict(list)
        for u in train_ids:
            for s in features[u]:
                self.sym2rec[s].append(u)
        # 症状IDF
        df = np.zeros(NUM_SYM)
        for u in train_ids:
            df[features[u]] += 1
        self.idf = np.log((1 + len(train_ids)) / (1 + df)) + 1

    def key(self, u):
        return tuple(sorted(self.features[u]))

    def lookup_row(self, uid):
        """精确匹配组计数；未命中返回None。"""
        k = self.key(uid)
        if k not in self.group:
            return None
        row = np.zeros(NUM_HERB)
        for i, c in self.group[k].items():
            row[i] = c
        return row

    def knn_row(self, uid, K=50, power=2.0, idf_weight=True):
        """Jaccard(可选IDF加权)近邻加权投票。"""
        syms = self.features[uid]
        w_sym = self.idf[syms] if idf_weight else np.ones(len(syms))
        cand = Counter()
        for s in syms:
            cand.update(self.sym2rec[s])
        sims = []
        for v, _inter in cand.items():
            vs = self.features[v]
            common = np.intersect1d(vs, syms)
            if idf_weight:
                inter = float(np.sum(self.idf[common]))
                uni = float(np.sum(self.idf[syms]) + np.sum(self.idf[vs]) - inter)
            else:
                inter, uni = len(common), len(set(syms) | set(vs))
            sims.append((inter / uni, v))
        sims.sort(reverse=True)
        row = np.zeros(NUM_HERB)
        for sim, v in sims[:K]:
            w = sim ** power
            if w <= 0:
                continue
            for i in self.labels[v]:
                row[i] += w
        return row


def f1_topk(S, k=5):
    """S: [N,805]分数矩阵。返回Top-5药id矩阵 [N,5]（按分数降序）。"""
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(S, idx, axis=1)
    order = np.argsort(-part, axis=1, kind='stable')
    return np.take_along_axis(idx, order, axis=1)


def hits_from_top(top, Y):
    """top: [N,5]; Y: [N,805] 0/1。"""
    hit = np.take_along_axis(Y, top, axis=1).sum(axis=1)
    g = Y.sum(axis=1)
    return (2.0 * hit / (5.0 + g)).mean()


class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden=(1024, 512), dropout=(0.3, 0.2), num_herb=NUM_HERB):
        super().__init__()
        layers, d = [], in_dim
        for h, p in zip(hidden, dropout):
            layers += [torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(p)]
            d = h
        layers += [torch.nn.Linear(d, num_herb)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, Ytr_idx, Xval, Yval, seed=2026, epochs=60, bs=256, lr=1e-3,
              wd=1e-5, pos_weight=None, patience=12, verbose=True, hidden=(1024, 512),
              dropout=(0.3, 0.2), sched='cosine', sym_dropout=0.0, n_sym=NUM_SYM):
    """Ytr_idx: 记录->药id列表; sym_dropout: 训练时随机屏蔽活跃症状的概率。
    返回(模型, 最佳val F1, 最佳epoch)。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = 'cpu'
    model = MLP(Xtr.shape[1], hidden=hidden, dropout=dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = None
    if sched == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    pw = None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    n = Xtr.shape[0]
    Ytr = np.zeros((n, NUM_HERB), dtype=np.float32)
    for r, items in enumerate(Ytr_idx):
        Ytr[r, list(items)] = 1.0
    Xtr_t = torch.from_numpy(Xtr)
    Ytr_t = torch.from_numpy(Ytr)
    Xval_t = torch.from_numpy(Xval)
    best_f1, best_state, best_ep, bad = -1, None, 0, 0
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            Xb = Xtr_t[b]
            if sym_dropout > 0:
                act = Xb[:, :n_sym] > 0
                drop = act & (torch.rand_like(Xb[:, :n_sym]) < sym_dropout)
                Xb = Xb.clone()
                Xb[:, :n_sym][drop] = 0
            logits = model(Xb)
            loss = loss_fn(logits, Ytr_t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            Sv = model(Xval_t).numpy()
        f1 = hits_from_top(f1_topk(Sv), Yval)
        if verbose:
            print(f'  ep{ep:03d} loss={tot/n:.6f} val_F1@5={f1:.5f}', flush=True)
        if f1 > best_f1:
            best_f1, best_ep, bad = f1, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if scheduler is not None:
            scheduler.step()
    model.load_state_dict(best_state)
    return model, best_f1, best_ep


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    out = []
    for s in range(0, X.shape[0], bs):
        out.append(model(torch.from_numpy(X[s:s + bs])).numpy())
    return np.concatenate(out)


def make_split(labels, seed=2026, ratio=0.1):
    return split_train(labels, ratio=ratio, seed=seed)
