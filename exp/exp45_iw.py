"""实验45: 按测试集构成做重要性加权训练 (协变量偏移修正)。

事实: 测试集不是训练集的随机抽样 —— 薄数据症状记录 19.2% vs 10.9%, 多症状 34.4% vs 29.1%,
心悸/胸闷/食欲不振/头晕等症状有 50%-78% 落在测试集。模型却按训练集构成训练。
做法: 用逻辑回归(症状multi-hot)判别 训练记录 vs 测试记录, 重要性权重
      w(x) = p_test(x) / p_train(x) = odds(x) * n_train / n_test,  截断到 [0.2, 5];
      训练时损失按 w 加权 (其余与 solution.train_net 完全相同: 同种子/批序/优化器/轮数)。
评估: 划分A新方子协议, 验证记录也按同一 w 加权(模拟测试构成), 与同种子的未加权模型配对比较。

用法:
  python exp/exp45_iw.py weights
  python exp/exp45_iw.py train --power 1.0 --role mlp --threads 5      # power: w的指数(0.5=半强度)
  python exp/exp45_iw.py eval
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

import solution
from data import load_data, load_name_vectors, split_train
from framework import f1_topk
from seedens_compose import pair_score, retrieval

CACHE = Path(__file__).resolve().parent / 'cache'
ROLE = {'mlp': 0.0, 'sd30': 0.3}


def make_features(features, ids, symptom_names):
    MH = np.zeros((len(ids), solution.NUM_SYM), dtype=np.float32)
    BG = np.zeros((len(ids), symptom_names.shape[1]), dtype=np.float32)
    for r, u in enumerate(ids):
        MH[r, features[u]] = 1.0
        BG[r] = symptom_names[features[u]].mean(0)
    return np.concatenate([MH, BG], 1)


def domain_weights(mh_tr, mh_other, l2=1e-3, epochs=40, lr=0.05):
    """逻辑回归判别 other(测试分布, y=1) vs tr(y=0); 返回 other 中每条记录的 w = p_other/p_tr。"""
    torch.manual_seed(0)
    X = torch.from_numpy(np.concatenate([mh_tr, mh_other]).astype(np.float32))
    y = torch.from_numpy(np.concatenate([np.zeros(len(mh_tr)), np.ones(len(mh_other))]).astype(np.float32))
    lin = nn.Linear(X.shape[1], 1)
    with torch.no_grad():
        lin.bias.fill_(np.log(len(mh_other) / len(mh_tr)))          # 先验对数几率, 让系数只学分布差异
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(lin(X).squeeze(1), y) + l2 * (lin.weight ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        logit = lin(torch.from_numpy(mh_other.astype(np.float32))).squeeze(1)
        odds = torch.sigmoid(logit) / (1 - torch.sigmoid(logit))
        w = odds.numpy() * len(mh_tr) / len(mh_other)
    return np.clip(w, 0.2, 5.0)


def get_weights(split='A'):
    """训练记录的权重用5折交叉打分(每折用其余4折训练判别器); 返回 (训练权重, 对照集合权重)。"""
    f = CACHE / f'iw_weights_{split}.npz'
    if f.exists():
        z = np.load(f)
        return z['train'], z['other']
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    all_train = sorted(labels)
    if split == 'A':
        train_ids, other_ids = split_train(labels, ratio=0.1, seed=2026)
    else:
        train_ids, other_ids = all_train, sorted(test)
    mh = lambda ids: make_features(features, ids, np.zeros((390, 0), dtype=np.float32))
    w_other = domain_weights(mh(train_ids), mh(other_ids))
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(train_ids)) % 5
    w_train = np.zeros(len(train_ids))
    for k in range(5):
        out = [train_ids[i] for i in np.where(fold == k)[0]]
        inn = [train_ids[i] for i in np.where(fold != k)[0]]
        w_train[fold == k] = domain_weights(mh(inn), mh(out))
    np.savez(f, train=w_train, other=w_other)
    print('[%s] 对照集合(验证/测试)权重: 中位数 %.2f, 10%%/90%%分位 %.2f/%.2f, 最大 %.2f | 训练: 有效样本量占比 %.1f%%' % (
        split, np.median(w_other), *np.percentile(w_other, [10, 90]), w_other.max(),
        100 * w_train.sum() ** 2 / (len(w_train) * (w_train ** 2).sum())), flush=True)
    return w_train, w_other


def train_weighted(X, Y, w, seed, epochs, symdrop, threads):
    """与 solution.train_net 相同, 仅损失按样本权重加权。"""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = solution.Net(X.shape[1], Y.shape[1], solution.HIDDEN, solution.DROPOUT)
    opt = torch.optim.AdamW(model.parameters(), lr=solution.LR, weight_decay=solution.WD)
    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=solution.LR * 0.01)
    Xt, Yt, wt = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(w.astype(np.float32))
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, solution.BATCH):
            b = perm[s:s + solution.BATCH]
            Xb = Xt[b]
            if symdrop > 0:
                act = Xb[:, :solution.NUM_SYM] > 0
                drop = act & (torch.rand_like(Xb[:, :solution.NUM_SYM]) < symdrop)
                Xb = Xb.clone()
                Xb[:, :solution.NUM_SYM][drop] = 0
            per = loss_fn(model(Xb), Yt[b]).mean(1)
            loss = (wt[b] * per).sum() / wt[b].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['weights', 'train', 'eval'])
    ap.add_argument('--power', type=float, default=1.0)
    ap.add_argument('--role', default='mlp', choices=list(ROLE))
    ap.add_argument('--threads', type=int, default=5)
    ap.add_argument('--split', default='A', choices=['A', 'full'])
    ap.add_argument('--seeds', default='', help='角色:种子, 需与基线成员一致以便配对; 默认 A: mlp:2026,sd30:12, full: mlp:7,sd30:21')
    args = ap.parse_args()
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    if args.split == 'A':
        train_ids, other_ids = split_train(labels, ratio=0.1, seed=2026)
    else:
        train_ids, other_ids = sorted(labels), sorted(test)
    seeds = dict(item.split(':') for item in (args.seeds or ('mlp:2026,sd30:12' if args.split == 'A' else 'mlp:7,sd30:21')).split(','))
    seeds = {k: int(v) for k, v in seeds.items()}
    if args.cmd == 'weights':
        get_weights(args.split)
        return
    if args.cmd == 'train':
        out = CACHE / f'iw_{args.split}_p{args.power:g}_{args.role}_s{seeds[args.role]}.npy'
        if out.exists():
            print('已存在, 跳过', flush=True)
            return
        w_train, _ = get_weights(args.split)
        X, Xo = make_features(features, train_ids, symptom_names), make_features(features, other_ids, symptom_names)
        Y = np.zeros((len(train_ids), len(herbs)), dtype=np.float32)
        for r, u in enumerate(train_ids):
            Y[r, sorted(labels[u])] = 1.0
        w = w_train ** args.power
        t0 = time.time()
        model = train_weighted(X, Y, w / w.mean(), seeds[args.role], solution.EPOCHS, ROLE[args.role], args.threads)
        np.save(out, solution.predict(model, Xo).astype(np.float32))
        print('完成 %s (%.0fs)' % (out.name, time.time() - t0), flush=True)
        return
    # eval (划分A)
    val_ids = other_ids
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
    _, w_val = get_weights('A')
    z = np.load(CACHE / 'retr_seed2026_0.1.npz')
    knn = {(K, p): np.load(CACHE / f'knn_K{K}_p{p}_idf1_seed2026.npy') for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
    R, bands = retrieval(z['L_log'], z['n_vec'], knn)
    Yn, gn = Y[novel], Y[novel].sum(1)
    wv = w_val[novel] / w_val[novel].mean()

    def f1s(S):
        f = 2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn)
        return f.mean(), (wv * f).sum() / wv.sum()

    ctrl = {role: CACHE / f'iw_A_p0_{role}_s{seeds[role]}.npy' for role in ROLE}     # 同代码路径、权重全为1的对照
    if all(f.exists() for f in ctrl.values()):
        base = {role: np.load(f) for role, f in ctrl.items()}
    else:
        base = {'mlp': np.load(CACHE / 'seedens_A_prodA_mlp.npy'), 'sd30': np.load(CACHE / 'sweepA_base.npy')}
    cands = [('对照(权重=1, 同代码路径)', base)]
    for p in (1.0, 0.5):
        fs = {role: CACHE / f'iw_A_p{p:g}_{role}_s{seeds[role]}.npy' for role in ROLE}
        if all(f.exists() for f in fs.values()):
            cands.append(('重要性加权 w^%g' % p, {role: np.load(f) for role, f in fs.items()}))
            cands.append(('仅前两段用加权模型 w^%g' % p, {'mlp': np.load(fs['mlp']), 'sd30': base['sd30']}))
            cands.append(('仅后两段用加权模型 w^%g' % p, {'mlp': base['mlp'], 'sd30': np.load(fs['sd30'])}))
    print('划分A 新方子 %d 条 | 配对成员: 同种子' % novel.sum())
    print('%-30s %10s %12s %12s' % ('模型分量(纯)', '未加权F1', '测试构成加权', '加权-未加权'))
    res = {}
    for name, run in cands:
        M = pair_score(run, bands)
        u, w = f1s(M)
        res[name] = (u, w)
        print('%-30s %.5f    %.5f    %+.5f' % (name, u, w, w - u))
    print()
    print('%-30s %10s %12s' % ('+分段查表/kNN', '未加权F1', '测试构成加权'))
    for name, run in cands:
        u, w = f1s(pair_score(run, bands) + R)
        print('%-30s %.5f    %.5f' % (name, u, w))


if __name__ == '__main__':
    main()
