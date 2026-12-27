"""实验30: 新协议下重调分段融合权重, 两个独立划分互为检验。

划分A: 随机10% (seed2026), 新方子验证记录~1264条
划分B: 后缀80%, 新方子验证记录~3430条
在A上调参 -> 在B上检验; 在B上调参 -> 在A上检验。
若两者一致, 说明调参结果可迁移(且协议可预测平台分)。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import f1_topk, load_all
from novelkit import novel_max_jaccard

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)


def load_split(name):
    if name == 'A':
        tr, va = split_train(labels, ratio=0.1, seed=2026)
        z = np.load(CACHE / 'retr_seed2026_0.1.npz')
        K = {'K50_p3': np.load(CACHE / 'knn_K50_p3.0_idf1_seed2026.npy'),
             'K50_p2': np.load(CACHE / 'knn_K50_p2.0_idf1_seed2026.npy'),
             'K100_p2': np.load(CACHE / 'knn_K100_p2.0_idf1_seed2026.npy')}
        M = {'mlp': np.load(CACHE / 'Sva_seed2026_ep80.npy'),
             'symdrop30': np.load(CACHE / 'mlp_symdrop0.3_val.npy'),
             'symdrop15': np.load(CACHE / 'mlp_symdrop0.15_val.npy')}
        mx = novel_max_jaccard(features, labels, tr, va)
    else:
        cut = int(len(all_train) * 0.8)
        tr, va = all_train[:cut], all_train[cut:]
        z = np.load(CACHE / 'retr_suffix.npz')
        K = {'K50_p3': z['K50p3'], 'K50_p2': z['K50p2'], 'K100_p2': z['K100p2']}
        M = {m: np.load(CACHE / f'{m}_suffix.npy') for m in ['mlp', 'symdrop30', 'symdrop15']}
        mx = np.load(CACHE / 'novel_mx_suffix.npy')
    nv = z['n_vec']
    L = z['L_log'].astype(np.float32)
    K = {k: np.log1p(np.maximum(v, 0)).astype(np.float32) for k, v in K.items()}
    M = {k: v.astype(np.float32) for k, v in M.items()}
    Y = np.zeros((len(va), 805), dtype=np.float32)
    for r, u in enumerate(va):
        Y[r, list(labels[u])] = 1.0
    return dict(nv=nv, L=L, K=K, M=M, Y=Y, novel=mx < 0.5 - 1e-9)


SP = {n: load_split(n) for n in ['A', 'B']}
for n, d in SP.items():
    print('划分%s: 验证%d条, 新方子%d条' % (n, len(d['nv']), d['novel'].sum()))


def f1_spec(d, spec):
    nv = d['nv']
    S = np.zeros_like(d['L'])
    for sel, (mk, wl, tau, wk, kk) in zip([nv == 0, nv == 1, (nv >= 2) & (nv <= 3), nv >= 4], spec):
        a = (nv / (nv + tau)) * wl
        S[sel] = d['M'][mk][sel] + (a[sel])[:, None] * d['L'][sel] + wk * d['K'][kk][sel]
    t = f1_topk(S[d['novel']])
    Y = d['Y'][d['novel']]
    return (2 * np.take_along_axis(Y, t, 1).sum(1) / (5 + Y.sum(1))).mean()


LIGHT = [('mlp', 1.0, 0.05, 1.5, 'K50_p3'), ('mlp', 1.0, 0.5, 1.5, 'K50_p3'),
         ('symdrop30', 2.0, 5.0, 1.0, 'K50_p2'), ('symdrop30', 1.0, 5.0, 1.0, 'K100_p2')]
print('light(线上0.19119):  A=%.5f  B=%.5f' % (f1_spec(SP['A'], LIGHT), f1_spec(SP['B'], LIGHT)))

GRID = [(mk, wl, tau, wk, kk) for mk in ['mlp', 'symdrop30', 'symdrop15']
        for wl in [0, 0.5, 1, 2] for tau in [0.5, 5] for wk in [0, 0.75, 1.5, 2.5]
        for kk in ['K50_p3', 'K50_p2', 'K100_p2']]


def tune(d):
    spec = [('symdrop30', 0.0, 0.5, 1.0, 'K50_p3')] * 4
    for b in range(4):
        best = (0, None)
        for g in GRID:
            t = list(spec)
            t[b] = g
            v = f1_spec(d, t)
            if v > best[0] + 1e-6:
                best = (v, g)
        spec[b] = best[1]
    return spec


for src, dst in [('A', 'B'), ('B', 'A')]:
    spec = tune(SP[src])
    print('在%s上调参 -> A=%.5f  B=%.5f' % (src, f1_spec(SP['A'], spec), f1_spec(SP['B'], spec)))
    for nm, c in zip(['未命中', 'n=1', 'n=2-3', 'n>=4'], spec):
        print('   %-6s %s' % (nm, c))
    if src == 'B':
        json.dump(spec, open(Path(__file__).resolve().parent / 'novel_tuned_from_B.json', 'w'), ensure_ascii=False)

# 简单的非分段配置
print()
print('--- 非分段的简单配置 ---')
for mk in ['mlp', 'symdrop30', 'symdrop15']:
    print('  纯%-10s        A=%.5f  B=%.5f' % (mk, f1_spec(SP['A'], [(mk, 0, 0.5, 0, 'K50_p3')] * 4), f1_spec(SP['B'], [(mk, 0, 0.5, 0, 'K50_p3')] * 4)))
for wk in [0.5, 1.0, 1.5, 2.0, 2.5]:
    s = [('symdrop30', 0, 0.5, wk, 'K50_p3')] * 4
    print('  symdrop30 + %.1f*kNN   A=%.5f  B=%.5f' % (wk, f1_spec(SP['A'], s), f1_spec(SP['B'], s)))
