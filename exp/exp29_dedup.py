"""实验29: 方子去重机制 (新协议下评估)。

测试集处方在训练侧无近重复 -> 正确的统计口径应是"每种不同方子数一次",
而不是按记录数(训练集7141条完全重复记录把热门方子重复计数)。
在随机划分(seed2026,10%)的新方子验证记录上评估:
  (1) 计数: 按记录 vs 按不同处方
  (2) 近邻投票: 按记录 vs 同方子只投一票 vs 近重复(>=0.5)只投一票
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import f1_topk, hits_from_top, load_all
from novelkit import knn_matrix, lookup_counts, novel_max_jaccard

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
m = len(val_ids)
Y = np.zeros((m, 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
mx = novel_max_jaccard(features, labels, train_ids, val_ids)
novel = mx < 0.5 - 1e-9
print('验证%d条, 新方子%d条' % (m, novel.sum()), flush=True)

M = {'mlp': np.load(CACHE / 'Sva_seed2026_ep80.npy').astype(np.float32),
     'symdrop30': np.load(CACHE / 'mlp_symdrop0.3_val.npy').astype(np.float32)}
z = np.load(CACHE / 'retr_seed2026_0.1.npz')
nv = z['n_vec']
C_rec, nv2 = lookup_counts(features, labels, train_ids, val_ids, 'record')
C_ex, _ = lookup_counts(features, labels, train_ids, val_ids, 'exact')
assert (nv == nv2).all()
L_rec, L_ex = np.log1p(C_rec).astype(np.float32), np.log1p(C_ex).astype(np.float32)
VAR = ((50, 3.0), (50, 2.0), (100, 2.0))
K = {}
for dd in [None, 'exact', 'near']:
    f = CACHE / f'knn_dedup_{dd}_seed2026.npz'
    if f.exists():
        q = np.load(f)
        K[dd] = {v: np.log1p(np.maximum(q[f'{v[0]}_{v[1]:g}'], 0)).astype(np.float32) for v in VAR}
    else:
        raw = knn_matrix(features, labels, train_ids, val_ids, VAR, dedup=dd, log=print)
        K[dd] = {v: np.log1p(np.maximum(x, 0)).astype(np.float32) for v, x in raw.items()}
        np.savez(f, **{f'{v[0]}_{v[1]:g}': x for v, x in raw.items()})
    print(f'kNN dedup={dd} 就绪', flush=True)


def f1(S, sel):
    t = f1_topk(S[sel])
    return 2 * np.take_along_axis(Y[sel], t, 1).sum(1) / (5 + Y[sel].sum(1))


def blend(L, Kd, wmul=1.0, wkn=1.0):
    """线上light配置, 计数权重乘wmul, 近邻权重乘wkn。"""
    S = np.zeros_like(L)
    for sel, mk, wl, tau, wk, v in [(nv == 0, 'mlp', 1.0, 0.05, 1.5, (50, 3.0)), (nv == 1, 'mlp', 1.0, 0.5, 1.5, (50, 3.0)),
                                    ((nv >= 2) & (nv <= 3), 'symdrop30', 2.0, 5.0, 1.0, (50, 2.0)), (nv >= 4, 'symdrop30', 1.0, 5.0, 1.0, (100, 2.0))]:
        a = (nv / (nv + tau)) * wl * wmul
        S[sel] = M[mk][sel] + (a[sel])[:, None] * L[sel] + wk * wkn * Kd[v][sel]
    return S


g = Y.sum(1)
def pure(S): return 2 * np.take_along_axis(Y, f1_topk(S), 1).sum(1) / (5 + g)
print()
print('--- 单信号在新方子验证集上的F1 ---')
print('  mlp模型           %.5f' % pure(M['mlp'])[novel].mean())
print('  symdrop30模型     %.5f' % pure(M['symdrop30'])[novel].mean())
print('  查表(按记录)      %.5f' % pure(L_rec)[novel].mean())
print('  查表(按不同处方)  %.5f' % pure(L_ex)[novel].mean())
for dd in K:
    print('  kNN K50p3 dedup=%-5s %.5f' % (dd, pure(K[dd][(50, 3.0)])[novel].mean()))
print()
print('--- light配置 (参照, 平台0.19119) ---')
print('  按记录计数+按记录近邻: %.5f' % f1(blend(L_rec, K[None]), novel).mean())
print('--- 去重计数 ---')
best = (0, None)
for wm in [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]:
    v = f1(blend(L_ex, K[None], wmul=wm), novel).mean()
    print('  按不同处方计数 x%-4.1f: %.5f (%+.5f)' % (wm, v, v - 0.18918))
    if v > best[0]: best = (v, ('计数去重x%g' % wm))
print('--- 去重近邻 ---')
for dd in ['exact', 'near']:
    for wn in [1.0, 1.5, 2.0]:
        v = f1(blend(L_rec, K[dd], wkn=wn), novel).mean()
        print('  近邻去重=%-5s 权重x%.1f: %.5f (%+.5f)' % (dd, wn, v, v - 0.18918))
        if v > best[0]: best = (v, ('近邻去重%s x%g' % (dd, wn)))
print('最优: %.5f %s' % best)
