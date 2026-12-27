"""实验47: 外部知识图谱(KDHR, 药侧 功效/性味/归经)能否提升新方子协议下的推荐?

外部数据: external/kdhr_sparse/KG (公开知识图谱, 不含任何处方/标签), 经 exp/build_kg_features.py 对齐到本词表。
四种用法:
  train   知识结构化输出层: logits = 自由输出层(H) + (H @ A^T) @ F^T, F = [功效SVD-64 | 性味50 | 归经12] (805 x k, 固定)
          对照组 --feat rand 使用同形状的高斯随机 F, 用于区分"知识结构"与"额外参数"的作用。
  smooth  后处理: 沿功效相似药传播分数  S' = z(S) + lam * (K @ z(S)), K = 功效余弦相似Top-k行归一化。
  cold    冷启动模拟: 从训练标签中抹掉 130 味药(训练频次 5~40, 按验证新方子出现次数取最多的),
          看知识特征能否把它们排回来; --mask-loss 让被抹去的药不进损失(不被当作负样本压低)。
  impute  零训练后处理: 用 cold 模型的分数, 按图谱邻居事后推算被抹去药的分数(线上可直接部署的形式)。
划分A(随机10%), 仅在新方子验证记录上评估。用法:
  python exp/exp47_kg.py smooth
  python exp/exp47_kg.py train --feat kg --threads 10
  python exp/exp47_kg.py cold --feat kg [--mask-loss] --threads 10
  python exp/exp47_kg.py impute --feat kg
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

from data import split_train
from framework import bge_mean, f1_topk, load_all, multihot

CACHE = Path(__file__).resolve().parent / 'cache'
NUM_SYM = 390


def herb_features(kind, n_eff=64, seed=0):
    """返回 (805, k) 的固定药侧特征矩阵; 未匹配到图谱的药特征为0。"""
    z = np.load(CACHE / 'kg_herb.npz')
    E, FL, GJ = z['effect'], z['flavor'], z['tropism']
    k_total = n_eff + FL.shape[1] + GJ.shape[1]
    if kind == 'rand':
        rng = np.random.default_rng(seed)
        F = rng.standard_normal((805, k_total)).astype(np.float32)
        F[z['matched'] == 0] = 0.0
        F = F / np.sqrt((F ** 2).sum(1, keepdims=True) + 1e-6)          # 每行单位范数
        return F
    # 功效矩阵截断SVD(行中心化), 再拼上性味/归经
    Ez = E - E.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Ez, full_matrices=False)
    Eff = (U[:, :n_eff] * S[:n_eff]).astype(np.float32)
    Eff = Eff / (Eff.std() + 1e-6) / np.sqrt(n_eff)
    extra = np.concatenate([FL, GJ], 1).astype(np.float32)
    extra = (extra - extra.mean(0)) / (extra.std(0) + 1e-6) / np.sqrt(extra.shape[1])
    F = np.concatenate([Eff, extra], 1)
    F[z['matched'] == 0] = 0.0
    F = F / np.sqrt((F ** 2).sum(1, keepdims=True) + 1e-6)
    return F.astype(np.float32)


class KGNet(nn.Module):
    def __init__(self, in_dim, F, hidden=(1024, 512), dropout=(0.3, 0.2)):
        super().__init__()
        layers, d = [], in_dim
        for h, p in zip(hidden, dropout):
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(p)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head_free = nn.Linear(d, 805)             # 逐味药的自由参数(与普通MLP相同)
        self.head_kg = nn.Linear(d, F.shape[1])        # 映射到知识特征空间
        self.register_buffer('F', torch.from_numpy(F))

    def forward(self, x):
        h = self.body(x)
        return self.head_free(h) + self.head_kg(h) @ self.F.T


def train_model(X, Y, F, seed=12, epochs=60, symdrop=0.3, threads=10, held=None):
    """held: 需排除出损失列的药ID(冷启动的"不抑制"变体), 其logit只由知识头的泛化决定。"""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = KGNet(X.shape[1], F)
    keep = torch.tensor([h for h in range(Y.shape[1]) if held is None or h not in set(held.tolist())])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, 256):
            b = perm[s:s + 256]
            Xb = Xt[b]
            if symdrop > 0:
                act = Xb[:, :NUM_SYM] > 0
                drop = act & (torch.rand_like(Xb[:, :NUM_SYM]) < symdrop)
                Xb = Xb.clone()
                Xb[:, :NUM_SYM][drop] = 0
            out = model(Xb)
            loss = loss_fn(out[:, keep], Yt[b][:, keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['smooth', 'train', 'cold', 'impute'])
    ap.add_argument('--feat', default='kg', choices=['kg', 'rand'])
    ap.add_argument('--threads', type=int, default=10)
    ap.add_argument('--mask-loss', action='store_true', help='cold: 被抹去的药不进损失(不作为负样本被压低)')
    args = ap.parse_args()
    features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
    train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
    Yn, gn = Y[novel], Y[novel].sum(1)

    def f1n(S):
        return (2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn)).mean()

    def zs(S):
        S = S.astype(np.float32)
        return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)

    if args.cmd == 'impute':
        # 零训练后处理: 用 cold 模型(被抹去的药从未作为正样本)的分数, 按图谱邻居事后推算被抹去药的分数
        # S'(h) = z(S_h) + lam * sum_j w_hj z(S_j), j 取功效余弦最近的 k 味"训练里有的药"。lam=inf 即完全推算。
        z = np.load(CACHE / 'kg_herb.npz')
        E = z['effect'].astype(np.float32)
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-6)
        sim = E @ E.T
        np.fill_diagonal(sim, 0)
        Ytr = np.zeros((len(train_ids), 805), dtype=np.float32)
        for r, u in enumerate(train_ids):
            Ytr[r, list(labels[u])] = 1.0
        freq = Ytr.sum(0)
        occ_val = Y[novel].sum(0)
        held = np.array(sorted([h for h in range(805) if 5 <= freq[h] <= 40], key=lambda h: (-occ_val[h], h))[:130])
        known = np.array([h for h in range(805) if h not in set(held.tolist())])
        Sn0 = np.load(CACHE / f'sweepA_cold_{args.feat}.npy').astype(np.float32)[novel]
        Z = zs(Sn0)
        Yh = Yn[:, held]
        rows_held = (Yh.sum(1) > 0)

        def report(label, S):
            top = f1_topk(S)
            in_top = np.isin(top, held)
            hit = (np.take_along_axis(Yn, top, 1) * in_top).sum()
            print('  %-28s 新方子F1 %.5f | 被抹去药进入Top-5 %5d 次, 命中 %4d (精确率 %.3f)' % (
                label, (2 * np.take_along_axis(Yn, f1_topk(S), 1).sum(1) / (5 + gn)).mean(),
                in_top.sum(), hit, hit / max(1, in_top.sum())), flush=True)

        print('事后推算(%s) | 被抹去药在验证新方子中出现 %d 次, 涉及 %d 条记录' % (args.feat, Yh.sum(), rows_held.sum()))
        report('不处理(lam=0)', Z)
        for k in (5, 20):
            simk = sim[np.ix_(held, known)]
            nb = np.argsort(-simk, axis=1)[:, :k]
            w = np.take_along_axis(simk, nb, 1)
            w = w / (w.sum(1, keepdims=True) + 1e-6)
            I = np.einsum('hk,nhk->hn', w, Z[:, known[nb]])         # (130, n_novel)
            for lam in (0.5, 1.0, 2.0, float('inf')):
                S2 = Z.copy()
                if np.isinf(lam):
                    S2[:, held] = I.T
                else:
                    S2[:, held] = Z[:, held] + lam * I.T
                report('k=%d lam=%s' % (k, 'inf' if np.isinf(lam) else '%g' % lam), S2)
    elif args.cmd == 'smooth':
        E = np.load(CACHE / 'kg_herb.npz')['effect'].astype(np.float32)
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-6)
        sim = E @ E.T
        np.fill_diagonal(sim, 0)
        cands = {'symdrop30(扫描base)': np.load(CACHE / 'sweepA_base.npy'),
                 'mlp(扫描sd0)': np.load(CACHE / 'sweepA_sd0.npy'),
                 'tower128': np.load(CACHE / 'sweepA_tower128.npy')}
        print('划分A 新方子 %d 条 | 功效相似度平滑 S\' = z(S) + lam * K z(S)' % novel.sum())
        for name, S0 in cands.items():
            Z = zs(S0)
            b = f1n(Z)
            line = '  %-20s 基准 %.5f' % (name, b)
            for k in (5, 20):
                K = np.zeros_like(sim)
                top = np.argsort(-sim, axis=1)[:, :k]
                np.put_along_axis(K, top, np.take_along_axis(sim, top, 1), 1)
                K = K / (K.sum(1, keepdims=True) + 1e-6)
                for lam in (0.1, 0.25, 0.5):
                    line += ' | k=%d lam=%.2f %+.5f' % (k, lam, f1n(Z + lam * (Z @ K.T)) - b)
            print(line, flush=True)
    else:
        X = np.concatenate([multihot(features, train_ids), bge_mean(features, train_ids, sym_bge)], 1)
        Xv = np.concatenate([multihot(features, val_ids), bge_mean(features, val_ids, sym_bge)], 1)
        Ytr = np.zeros((len(train_ids), 805), dtype=np.float32)
        for r, u in enumerate(train_ids):
            Ytr[r, list(labels[u])] = 1.0
        held = None
        if args.cmd == 'cold':
            # 冷启动模拟: 选 130 味训练频次 5~40 的药, 从训练标签中彻底抹去(测试独有药的真实情形), 看知识特征能否把它们排回来
            freq = Ytr.sum(0)
            occ_val = Y[novel].sum(0)
            pool = [h for h in range(805) if 5 <= freq[h] <= 40]
            held = np.array(sorted(pool, key=lambda h: (-occ_val[h], h))[:130])
            Ytr[:, held] = 0.0
            print('抹掉 %d 味药(训练频次 5~40), 它们在验证新方子中共出现 %d 次, 涉及 %d 条记录' % (
                len(held), occ_val[held].sum(), (Y[novel][:, held].sum(1) > 0).sum()), flush=True)
        F = herb_features(args.feat)
        t0 = time.time()
        mask = args.mask_loss
        model = train_model(X, Ytr, F, threads=args.threads, held=held if mask else None)
        with torch.inference_mode():
            S = np.concatenate([model(torch.from_numpy(Xv[s:s + 4096])).numpy() for s in range(0, len(Xv), 4096)])
        S = S.astype(np.float32)
        tag = ('coldmask' if mask else 'cold') if args.cmd == 'cold' else 'kgnet'
        np.save(CACHE / f'sweepA_{tag}_{args.feat}.npy', S)
        print('A %s(%s, k=%d%s) 新方子F1=%.5f (%.0fs)' % (
            tag.upper(), args.feat, F.shape[1], ', 不抑制' if mask else '', f1n(S), time.time() - t0), flush=True)
        if held is not None:
            Sn, Yh = S[novel], Yn[:, held]
            top = f1_topk(Sn)
            in_top = np.isin(top, held)
            hit = (np.take_along_axis(Yn, top, 1) * in_top).sum()
            total = Yh.sum()
            print('   被抹去的药进入Top-5共 %d 次, 其中命中 %d 次 (精确率 %.2f); 验证新方子中它们共出现 %d 次 -> 召回 %.3f' % (
                in_top.sum(), hit, hit / max(1, in_top.sum()), total, hit / max(1, total)), flush=True)
            # 与校准无关的排序指标: 只看130味被抹去的药内部的先后
            order = np.argsort(-Sn[:, held], axis=1)
            has = Yh.sum(1) > 0
            k1 = np.take_along_axis(Yh, order[:, :1], 1).ravel()
            k5 = np.take_along_axis(Yh, order[:, :5], 1).sum(1)
            base = (Yh[has].sum(1) / len(held))
            print('   含被抹去药的 %d 条记录: 其中排第1的命中 %.3f (随机 %.3f) | 前5内平均命中 %.3f (随机 %.3f)' % (
                has.sum(), k1[has].mean(), base.mean(), k5[has].mean(), (5 * base).mean()), flush=True)
            # 真药(被抹去的)在全部805味药中的平均百分位排名, 越小越好
            rows, cols = np.nonzero(Yh)
            pct = (Sn[rows] > Sn[rows, held[cols]][:, None]).mean(1).mean()
            print('   真药在805味药中的平均百分位 %.3f (随机期望 0.500)' % pct, flush=True)
