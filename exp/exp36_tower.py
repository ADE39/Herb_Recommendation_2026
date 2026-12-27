"""实验36: 放大版双塔(药侧ID嵌入+药名向量, 低秩内积打分) 在新方子协议下的表现。

官方基线双塔(dim=32, 50轮)在新方子协议下为 0.179(平台0.174)。本实验把维度放大并
加dropout/余弦调度, 检验"药侧结构的低秩模型"是否更擅长泛化到新方子。
注意: 协议对带药侧结构的模型偏乐观约0.005, 读数时需打折。
用法: python exp/exp36_tower.py --dim 64
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import load_name_vectors, pad_symptoms, split_train
from framework import f1_topk, hits_from_top, load_all

CACHE = Path(__file__).resolve().parent / 'cache'


class Tower(nn.Module):
    def __init__(self, n_sym, n_herb, sym_bge, herb_bge, dim=64, hidden=256, dropout=0.3):
        super().__init__()
        self.sym_emb = nn.Embedding(n_sym + 1, dim, padding_idx=0)
        self.herb_emb = nn.Embedding(n_herb, dim)
        self.register_buffer('sym_bge', F.pad(sym_bge, (0, 0, 1, 0)))
        self.register_buffer('herb_bge', herb_bge)
        self.sym_tower = nn.Sequential(nn.Linear(dim + sym_bge.shape[1], hidden), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.herb_tower = nn.Sequential(nn.Linear(dim + herb_bge.shape[1], hidden), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, symptoms):
        mask = symptoms.ne(0).unsqueeze(-1)
        sv = torch.cat((self.sym_emb(symptoms), self.sym_bge[symptoms]), dim=-1)
        pooled = (sv * mask).sum(1) / mask.sum(1).clamp_min(1)
        hv = self.herb_tower(torch.cat((self.herb_emb.weight, self.herb_bge), dim=-1))
        return self.sym_tower(pooled) @ hv.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--threads', type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
    train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
    sym_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(ROOT / 'features' / 'herb_bge.npz', herbs, 'item_ids', 'herb_names')
    torch.manual_seed(2026)
    np.random.seed(2026)
    model = Tower(len(symptoms), len(herbs), sym_names, herb_names, args.dim, dropout=args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    x_tr = pad_symptoms(features, train_ids, 'cpu')
    x_va = pad_symptoms(features, val_ids, 'cpu')
    Ytr = torch.zeros((len(train_ids), 805))
    for r, u in enumerate(train_ids):
        Ytr[r, list(labels[u])] = 1.0
    rng = np.random.default_rng(2026)
    n = len(train_ids)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, 256):
            b = perm[s:s + 256]
            loss = loss_fn(model(x_tr[torch.as_tensor(b)]), Ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    S = np.concatenate([model(x_va[s:s + 2048]).detach().numpy() for s in range(0, len(val_ids), 2048)]).astype(np.float32)
    fn = (2 * np.take_along_axis(Y[novel], f1_topk(S[novel]), 1).sum(1) / (5 + Y[novel].sum(1))).mean()
    fa = hits_from_top(f1_topk(S), Y)
    name = f'tower{args.dim}'
    np.save(CACHE / f'sweepA_{name}.npy', S)
    json.dump(dict(cfg=dict(arch='tower', dim=args.dim, dropout=args.dropout, epochs=args.epochs),
                   split='A', novel_f1=float(fn), all_f1=float(fa), sec=time.time() - t0),
              open(CACHE / f'sweepA_{name}.json', 'w'), ensure_ascii=False)
    print('A %-9s 新方子F1=%.5f 全验证F1=%.5f (%.0fs)' % (name, fn, fa, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
