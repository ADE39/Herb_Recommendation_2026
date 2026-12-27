"""研究报告用: 28 个配置各自的单模型分数, 以及单模型 + 分段检索项 之后的分数 (划分A 新方子协议)。
用法: .venv/Scripts/python.exe -X utf8 report/sweep_table.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp'))
sys.stdout.reconfigure(encoding='utf-8')
from configs import MLP_FAMILY
from data import load_data, split_train
from framework import f1_topk
from seedens_compose import bands_of, BANDS

CACHE = ROOT / 'exp' / 'cache'
features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
_, val_ids = split_train(labels, ratio=0.1, seed=2026)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
z = np.load(CACHE / 'retr_seed2026_0.1.npz')
L, nv = z['L_log'], z['n_vec']
KM = {(K, p): np.load(CACHE / f'knn_K{K}_p{p}_idf1_seed2026.npy') for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
bands = bands_of(nv)
Yn, gn = Y[novel], Y[novel].sum(1)


def f1n(S):
    return float((2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn)).mean())


def plus_retrieval(M):
    out = np.zeros_like(L)
    for b, (wl, tau, wk, K, p) in enumerate(BANDS):
        sel = bands == b
        a = nv[sel] / (nv[sel] + tau) * wl
        out[sel] = M[sel] + a[:, None] * L[sel] + wk * KM[(K, p)][sel]
    return out


rows = []
for n in MLP_FAMILY:
    f = CACHE / f'sweepA_{n}.npy'
    if f.exists():
        S = np.load(f).astype(np.float32)
        rows.append((f1n(S), f1n(plus_retrieval(S)), n))
rows.sort(reverse=True)
pure = np.array([r[0] for r in rows])
ret = np.array([r[1] for r in rows])
print('配置数 %d | 纯模型: 最低 %.4f 最高 %.4f 均值 %.4f 标准差 %.4f | 加检索: 最低 %.4f 最高 %.4f 均值 %.4f' % (
    len(rows), pure.min(), pure.max(), pure.mean(), pure.std(ddof=1), ret.min(), ret.max(), ret.mean()))
print('%-12s %8s %8s' % ('配置', '纯模型', '+检索'))
for a, b_, n in rows:
    print('%-12s %.4f   %.4f' % (n, a, b_))
