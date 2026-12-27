"""实验28: "新方子协议"是否与划分方式无关? 在随机划分(seed2026, 10%)上复检。

若协议成立, 则在随机划分上筛选"同主症近重复方子Jaccard<0.5"的验证记录,
light/heavy 的F1也应接近平台分(0.19119 / 0.18701)。这样就可以用任意
随机K折(每折做新方子筛选)得到大量独立验证集用于稳健调参。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import f1_topk, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
n, m = len(train_ids), len(val_ids)
Ytr = np.zeros((n, 805), dtype=np.float32)
for r, u in enumerate(train_ids):
    Ytr[r, list(labels[u])] = 1.0
Y = np.zeros((m, 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
gtr, g = Ytr.sum(1), Y.sum(1)
inter = Y @ Ytr.T
J = inter / (g[:, None] + gtr[None, :] - inter)
same = np.array([features[u][0] for u in val_ids])[:, None] == np.array([features[u][0] for u in train_ids])[None, :]
mx = np.where(same, J, -1.0).max(1).astype(np.float32)

z = np.load(CACHE / 'retr_seed2026_0.1.npz')
nv = z['n_vec']
L = z['L_log'].astype(np.float32)
KM = {'K50_p3': np.log1p(np.load(CACHE / 'knn_K50_p3.0_idf1_seed2026.npy')).astype(np.float32),
      'K50_p2': np.log1p(np.load(CACHE / 'knn_K50_p2.0_idf1_seed2026.npy')).astype(np.float32),
      'K100_p2': np.log1p(np.load(CACHE / 'knn_K100_p2.0_idf1_seed2026.npy')).astype(np.float32)}
M = {'mlp': np.load(CACHE / 'Sva_seed2026_ep80.npy').astype(np.float32),
     'symdrop30': np.load(CACHE / 'mlp_symdrop0.3_val.npy').astype(np.float32),
     'symdrop15': np.load(CACHE / 'mlp_symdrop0.15_val.npy').astype(np.float32)}


def score(spec, sel):
    S = np.zeros_like(L)
    for s, (mk, wl, tau, wk, kk) in zip([nv == 0, nv == 1, (nv >= 2) & (nv <= 3), nv >= 4], spec):
        a = (nv / (nv + tau)) * wl
        S[s] = M[mk][s] + (a[s])[:, None] * L[s] + wk * KM[kk][s]
    t = f1_topk(S[sel])
    return 2 * np.take_along_axis(Y[sel], t, 1).sum(1) / (5 + g[sel])


CONFIGS = {
    'light (平台0.19119)': ([('mlp', 1.0, 0.05, 1.5, 'K50_p3'), ('mlp', 1.0, 0.5, 1.5, 'K50_p3'),
                             ('symdrop30', 2.0, 5.0, 1.0, 'K50_p2'), ('symdrop30', 1.0, 5.0, 1.0, 'K100_p2')], 0.19119),
    'heavy (平台0.18701)': ([('symdrop30', 4.0, 0.05, 0.5, 'K50_p3'), ('symdrop30', 16.0, 0.05, 1.5, 'K100_p2'),
                             ('symdrop15', 8.0, 2.0, 0.5, 'K100_p2'), ('mlp', 4.0, 2.0, 0.75, 'K50_p2')], 0.18701),
}
nsym = np.array([len(features[u]) for u in val_ids])
novel = mx < 0.5 - 1e-9
print('随机划分(10%%验证, %d条): 新方量子集 %d 条 (%.1f%%), 多症状占比 %.3f (测试集 0.344)' % (
    m, novel.sum(), 100 * novel.mean(), (nsym[novel] >= 2).mean()))
print('%-20s %10s %12s %12s %10s' % ('配置', '平台实际', '旧协议预测', '新协议预测', '新协议误差'))
for name, (spec, plat) in CONFIGS.items():
    old = score(spec, np.ones(m, bool)).mean()
    new = score(spec, novel).mean()
    print('%-20s %10.5f %12.5f %12.5f %+10.5f' % (name, plat, old, new, new - plat))
