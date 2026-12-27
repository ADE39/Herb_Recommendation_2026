"""实验18: 药侧语义混合头 (herb tower) + 更深MLP, 后缀80协议验证。

核心动机: 当前输出头是805个药各自独立的线性权重, 278种药出现<20次,
罕见药权重估计差。混合头给每个药叠加一个通过药名BGE向量共享的结构化
得分: logits = W·h + gamma * (P·h)·BGE_herb^T, 让罕见药从名称语义借强度。

对照(后缀80已有缓存): mlp=0.23320, symdrop30=0.23174, 融合最优=0.23491。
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
Xtr, Xva = np.concatenate([MH_tr, BG_tr], 1), np.concatenate([MH_va, BG_va], 1)
Ytr = np.zeros((len(train_ids), NUM_HERB), dtype=np.float32)
for r, u in enumerate(train_ids):
    Ytr[r, list(labels[u])] = 1.0
Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
Xva_t = torch.from_numpy(Xva)


class HybridHead(nn.Module):
    """902维输入 -> 1024 -> 512; logits = W·h + gamma*(P·h)·BGE^T。"""

    def __init__(self, in_dim, bge):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.2),
        )
        self.head = nn.Linear(512, NUM_HERB)
        self.proj = nn.Linear(512, 512, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.5))
        self.register_buffer('bge', bge.clone())

    def forward(self, x):
        h = self.net(x)
        return self.head(h) + self.gamma * (self.proj(h) @ self.bge.T)


class DeepMLP(nn.Module):
    """902 -> 2048 -> 1024 -> 805, 带LayerNorm。"""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 2048), nn.LayerNorm(2048), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(2048, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(1024, NUM_HERB),
        )

    def forward(self, x):
        return self.net(x)


def train(model, seed, epochs=80, lr=1e-3, symdrop=0.0, bs=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    rng = np.random.default_rng(seed)
    n_sym = 390
    n = Xtr.shape[0]
    best_f1, best_state, best_ep, bad = -1, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            Xb = Xtr_t[b]
            if symdrop > 0:
                act = Xb[:, :n_sym] > 0
                drop = act & (torch.rand_like(Xb[:, :n_sym]) < symdrop)
                Xb = Xb.clone()
                Xb[:, :n_sym][drop] = 0
            loss = loss_fn(model(Xb), Ytr_t[b])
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
    return best_f1, best_ep


RUNS = [
    ('hybrid', lambda: HybridHead(Xtr.shape[1], torch.from_numpy(herb_bge)), 2026, 0.0, 80),
    ('hybrid_sd30', lambda: HybridHead(Xtr.shape[1], torch.from_numpy(herb_bge)), 12, 0.3, 80),
    ('deep', lambda: DeepMLP(Xtr.shape[1]), 21, 0.0, 100),
]
for name, ctor, seed, sdp, ep in RUNS:
    f_cache = CACHE / f'{name}_{TAG}.npy'
    if f_cache.exists():
        S = np.load(f_cache)
        print(f'{name} 已缓存: F1={hits_from_top(f1_topk(S), va_truth):.5f}', flush=True)
        continue
    t0 = time.time()
    torch.use_deterministic_algorithms(True)
    model = ctor()
    f1, best_ep = train(model, seed, epochs=ep, symdrop=sdp)
    model.eval()
    with torch.no_grad():
        S = np.concatenate([model(Xva_t[s:s + 4096]).numpy()
                            for s in range(0, Xva.shape[0], 4096)])
    np.save(f_cache, S)
    print(f'{name}: val F1@5={f1:.5f} @ep{best_ep} ({time.time()-t0:.0f}s)', flush=True)
    if name == 'hybrid':
        print(f'  gamma = {float(model.gamma):.3f}', flush=True)
