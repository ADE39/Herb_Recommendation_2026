"""最终提交相关: 多配置模型集成 + 分段查表/kNN 融合 (以及线上配置的回归自检)。

模型分量 = 28个固定轮次配置(exp/configs.py)的逐行z-score平均(还原到base的logit尺度),
再按 solution.py 完全相同的分段公式叠加查表计数与kNN投票:
    S = 模型 + n/(n+tau)*wl*log1p(同组合计数) + wk*log1p(kNN投票)
结果(新方子协议, 划分A): 28成员集成 纯 0.1909 / 融合 0.1898, 线上配置 0.1904(固定轮次模型),
按测试集构成加权 0.1900-0.1902 vs 0.1914 —— 集成**未采用**, 提交仍为 result_env_check/submission.csv。
保留本脚本是因为 `compose --mode light` 能由缓存逐字节复现线上提交文件(融合公式的回归自检)。

用法:
  python exp/final_ensemble.py train --members all --threads 4        # 训练成员并把测试集分数写入缓存
  python exp/final_ensemble.py compose --out result_ensemble          # 由缓存合成提交文件
  python exp/final_ensemble.py compose --mode light --out result_check # 自检: 复现线上配置
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from configs import BASE, CONFIGS, MLP_FAMILY
from data import write_submission
from framework import bge_mean, load_all, multihot
import trainlib

CACHE = Path(__file__).resolve().parent / 'cache'
# 与 solution.BANDS 一致: (wl, tau, wk, K, power), 依次对应 未命中 / n=1 / n=2-3 / n>=4
BANDS = [(1.0, 0.05, 1.5, 50, 3.0), (1.0, 0.5, 1.5, 50, 3.0), (2.0, 5.0, 1.0, 50, 2.0), (1.0, 5.0, 1.0, 100, 2.0)]


def member_scores(name):
    return np.load(CACHE / f'final_test_{name}.npy')


def z_average(names):
    """逐行z-score后平均, 再乘以base成员的平均logit标准差, 使检索项的相对权重与单模型时一致。"""
    acc = None
    for n in names:
        S = member_scores(n).astype(np.float32)
        Z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
        acc = Z if acc is None else acc + Z
    return acc / len(names) * member_scores('base').astype(np.float32).std(1).mean()


def blend(M, L_log, n_vec, knn):
    """与 solution.run 的分段评分逐项一致。knn: {(K, power): 已做 log1p(max(·,0)) 的投票矩阵}"""
    bands = np.zeros(len(n_vec), dtype=np.int64)
    bands[n_vec == 1] = 1
    bands[(n_vec >= 2) & (n_vec <= 3)] = 2
    bands[n_vec >= 4] = 3
    S = np.zeros_like(M)
    for b, (wl, tau, wk, K, power) in enumerate(BANDS):
        sel = bands == b
        a = n_vec[sel] / (n_vec[sel] + tau) * wl
        S[sel] = M[sel] + a[:, None] * L_log[sel] + wk * knn[(K, power)][sel]
    return S


def train(args):
    names = MLP_FAMILY if args.members == 'all' else args.members.split(',')
    features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
    train_ids, test_ids = sorted(labels), sorted(test)
    Y = np.zeros((len(train_ids), 805), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Y[r, list(labels[u])] = 1.0
    feats = {}

    def get(mode):
        if mode not in feats:
            parts = [multihot(features, train_ids), multihot(features, test_ids)]
            if mode in ('both', 'bge'):
                parts += [bge_mean(features, train_ids, sym_bge), bge_mean(features, test_ids, sym_bge)]
            if mode == 'mh':
                feats[mode] = (parts[0], parts[1])
            else:
                feats[mode] = (np.concatenate(parts[:3:2], 1), np.concatenate(parts[1::2], 1))
        return feats[mode]

    for name in names:
        out = CACHE / f'final_test_{name}.npy'
        if out.exists():
            print(f'跳过 {name} (已有缓存)', flush=True)
            continue
        cfg = dict(BASE)
        cfg.update(CONFIGS[name])
        if cfg['in_mode'] != 'both':
            cfg['symdrop'] = 0.0
        X, Xt = get(cfg['in_mode'])
        t0 = time.time()
        model = trainlib.train(X, Y, cfg['seed'], epochs=cfg['epochs'], hidden=cfg['hidden'], dropout=cfg['dropout'],
                               norm=cfg['norm'], wd=cfg['wd'], lr=cfg['lr'], bs=cfg['bs'], symdrop=cfg['symdrop'],
                               loss=cfg['loss'], threads=args.threads, bottleneck=cfg['bottleneck'])
        S = trainlib.predict(model, Xt).astype(np.float32)
        np.save(out, S)
        print(f'完成 {name} ({time.time() - t0:.0f}s)', flush=True)


def compose(args):
    z = np.load(CACHE / 'test_signals.npz')
    test_ids = z['test_ids']
    knn = {(K, p): z[f'knn_K{K}_p{int(p)}'] for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
    L_log, n_vec = z['L_log'], z['n_vec']      # 保持float64, 与 solution.run 的运算精度一致
    if args.mode == 'light':                       # 自检: 线上配置(sd0用于前两段, symdrop30用于后两段)
        M = z['model_mlp'].astype(np.float32).copy()
        high = (n_vec >= 2)
        M[high] = z['model_symdrop30'][high]
        members = ['mlp', 'symdrop30']
    else:
        members = MLP_FAMILY if args.members == 'all' else args.members.split(',')
        M = z_average(members)
    S = blend(M, L_log, n_vec, knn)
    ranked = np.argsort(-S, axis=1, kind='stable')[:, :5]
    predictions = {int(u): row.tolist() for u, row in zip(test_ids, ranked)}
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f'{args.out} 非空')
    args.out.mkdir(parents=True, exist_ok=True)
    write_submission(args.out / 'submission.csv', predictions)
    info = dict(mode=args.mode, members=members, bands=BANDS,
                band_share=[float((b == np.searchsorted([1, 2, 4], n_vec, side='right')).mean()) for b in range(4)])
    (args.out / 'ensemble.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已生成 {args.out / "submission.csv"} | 模式={args.mode} 成员数={len(members)}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='多配置集成 + 分段查表/kNN 融合')
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--members', default='all')
    t.add_argument('--threads', type=int, default=4)
    t.set_defaults(fn=train)
    c = sub.add_parser('compose')
    c.add_argument('--members', default='all')
    c.add_argument('--mode', default='ensemble', choices=['ensemble', 'light'])
    c.add_argument('--out', type=Path, default=ROOT / 'result_ensemble')
    c.set_defaults(fn=compose)
    a = ap.parse_args()
    a.fn(a)
