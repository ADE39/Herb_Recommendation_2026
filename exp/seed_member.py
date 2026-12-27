"""训练"线上配方"的一个模型成员(与 solution.py 完全相同的网络、训练器与轮数), 保存其对验证/测试集的logit。

线上配方 = 两个固定60轮的MLP: mlp(symdrop=0, 种子a) 用于 n=0/1 段, symdrop30(symdrop=0.3, 种子b) 用于 n>=2 段。
换种子后单个成员的分数只有正负0.002的随机波动(平台实测: 种子2026/12 -> 0.19119, 种子7/21 -> 0.19185);
本脚本产出成员, 由 exp/seedens_compose.py 把多个种子的成员平均后再做分段融合。

用法:
  python exp/seed_member.py --tag s7 --role mlp  --seed 7    --split full --threads 5
  python exp/seed_member.py --tag s7 --role sd30 --seed 21   --split A
输出: exp/cache/seedens_{split}_{tag}_{role}.npy   (split=full: 测试集logit; split=A: 划分A验证集logit)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

import solution
from data import load_data, load_name_vectors, split_train

CACHE = Path(__file__).resolve().parent / 'cache'
ROLE = {'mlp': 0.0, 'sd30': 0.3}            # 角色 -> 训练时SymDropout概率(与 solution.MODEL_SPECS 一致)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--role', required=True, choices=list(ROLE))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--split', default='full', choices=['full', 'A'])
    ap.add_argument('--threads', type=int, default=5)
    args = ap.parse_args()
    out = CACHE / f'seedens_{args.split}_{args.tag}_{args.role}.npy'
    if out.exists():
        print(f'已存在, 跳过: {out.name}', flush=True)
        sys.exit(0)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    all_train = sorted(labels)
    if args.split == 'full':
        train_ids, eval_ids = all_train, sorted(test)
    else:
        train_ids, eval_ids = split_train(labels, ratio=0.1, seed=2026)

    def make_features(ids):
        MH = np.zeros((len(ids), solution.NUM_SYM), dtype=np.float32)
        BG = np.zeros((len(ids), symptom_names.shape[1]), dtype=np.float32)
        for r, u in enumerate(ids):
            MH[r, features[u]] = 1.0
            BG[r] = symptom_names[features[u]].mean(0)
        return np.concatenate([MH, BG], 1)

    X = make_features(train_ids)
    Y = np.zeros((len(train_ids), len(herbs)), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Y[r, sorted(labels[u])] = 1.0
    t0 = time.time()
    model, _ = solution.train_net(X, Y, args.seed, solution.EPOCHS, ROLE[args.role], verbose=False)
    S = solution.predict(model, make_features(eval_ids)).astype(np.float32)
    np.save(out, S)
    print(f'完成 {args.split}/{args.tag}/{args.role} seed={args.seed} ({time.time() - t0:.0f}s)', flush=True)
