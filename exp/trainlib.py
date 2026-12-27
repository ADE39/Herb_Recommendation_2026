"""通用固定轮数训练器(无验证集早停), 供新方子协议下的模型扫描使用。"""
import random

import numpy as np
import torch
from torch import nn

NUM_SYM = 390


def build(in_dim, out_dim, hidden, dropout, norm=None, bottleneck=None):
    """bottleneck: 非None时在输出层前加 低秩瓶颈(Linear->GELU->Linear), 模拟双塔的低秩打分。"""
    layers, d = [], in_dim
    for h, p in zip(hidden, dropout):
        layers.append(nn.Linear(d, h))
        if norm == 'ln':
            layers.append(nn.LayerNorm(h))
        elif norm == 'bn':
            layers.append(nn.BatchNorm1d(h))
        layers += [nn.GELU(), nn.Dropout(p)]
        d = h
    if bottleneck:
        layers += [nn.Linear(d, bottleneck), nn.GELU()]
        d = bottleneck
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def make_loss(kind):
    if kind == 'bce':
        return nn.BCEWithLogitsLoss()
    if kind.startswith('pw'):
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(kind[2:])))
    return None


def train(Xtr, Ytr, seed, epochs=60, hidden=(1024, 512), dropout=(0.3, 0.2), norm=None,
          wd=1e-5, lr=1e-3, bs=256, symdrop=0.3, loss='bce', threads=5, bottleneck=None):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build(Xtr.shape[1], Ytr.shape[1], hidden, dropout, norm, bottleneck)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    loss_fn = make_loss(loss)
    tgt_t = Yt * (0.9 if loss == 't09' else 1.0)
    gsz = Yt.sum(1, keepdim=True).clamp_min(1)
    rng = np.random.default_rng(seed)
    n = Xtr.shape[0]
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            Xb = Xt[b]
            if symdrop > 0:
                act = Xb[:, :NUM_SYM] > 0
                drop = act & (torch.rand_like(Xb[:, :NUM_SYM]) < symdrop)
                Xb = Xb.clone()
                Xb[:, :NUM_SYM][drop] = 0
            out = model(Xb)
            if loss == 'softmax':
                logp = torch.log_softmax(out, dim=1)
                loss_v = -(Yt[b] / gsz[b] * logp).sum(1).mean()
            elif loss == 't09':
                loss_v = nn.functional.binary_cross_entropy_with_logits(out, tgt_t[b])
            else:
                loss_v = loss_fn(out, Yt[b])
            opt.zero_grad(set_to_none=True)
            loss_v.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[s:s + bs])).numpy()
                           for s in range(0, X.shape[0], bs)]).astype(np.float32)
