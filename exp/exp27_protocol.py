"""实验27: 用"新方子协议"预测其余三个已提交配置的平台分数 (协议的事前验证)。

协议: 验证记录中, 其处方与"同主症"的任意训练记录的Jaccard均 < 0.5 的子集。
已知平台分: light=0.19119, heavy=0.18701, v3=0.18600, 基线双塔=0.17427。
其中light已用于发现协议; heavy/v3/基线三项为事前预测。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, hits_from_top, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
prefix, val_ids = all_train[:cut], all_train[cut:]
n, m = len(prefix), len(val_ids)
Ytr = np.zeros((n, 805), dtype=np.float32)
for r, u in enumerate(prefix):
    Ytr[r, list(labels[u])] = 1.0
Y = np.zeros((m, 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
gtr, g = Ytr.sum(1), Y.sum(1)
inter = Y @ Ytr.T
J = inter / (g[:, None] + gtr[None, :] - inter)
chief_tr = np.array([features[u][0] for u in prefix])
chief_va = np.array([features[u][0] for u in val_ids])
J_same = np.where(chief_va[:, None] == chief_tr[None, :], J, -1.0)
mx_same = J_same.max(1).astype(np.float32)
np.save(CACHE / 'novel_mx_suffix.npy', mx_same)       # 供后续实验复用

z = np.load(CACHE / 'retr_suffix.npz')
nv = z['n_vec']
L = z['L_log'].astype(np.float32)
KM = {'K50_p3': np.log1p(np.maximum(z['K50p3'], 0)).astype(np.float32),
      'K50_p2': np.log1p(np.maximum(z['K50p2'], 0)).astype(np.float32),
      'K100_p2': np.log1p(np.maximum(z['K100p2'], 0)).astype(np.float32)}
names = ['mlp', 'symdrop30', 'symdrop15', 'deep', 'hybrid', 'hybrid_sd30']
M = {k: np.load(CACHE / f'{k}_suffix.npy').astype(np.float32) for k in names}
f = CACHE / 'baseline_suffix.npy'
if f.exists():
    M['baseline'] = np.load(f).astype(np.float32)

CONFIGS = {   # (model, wl, tau, wk, knn) x [未命中, n=1, n=2-3, n>=4], 平台分
    'light (0.19119)': ([('mlp', 1.0, 0.05, 1.5, 'K50_p3'), ('mlp', 1.0, 0.5, 1.5, 'K50_p3'),
                         ('symdrop30', 2.0, 5.0, 1.0, 'K50_p2'), ('symdrop30', 1.0, 5.0, 1.0, 'K100_p2')], 0.19119),
    'heavy (0.18701)': ([('symdrop30', 4.0, 0.05, 0.5, 'K50_p3'), ('symdrop30', 16.0, 0.05, 1.5, 'K100_p2'),
                         ('symdrop15', 8.0, 2.0, 0.5, 'K100_p2'), ('mlp', 4.0, 2.0, 0.75, 'K50_p2')], 0.18701),
    'v3    (0.18600)': ([('deep', 0.0, 0.05, 1.5, 'K50_p3'), ('deep', 2.0, 0.05, 1.0, 'K50_p3'),
                         ('hybrid', 0.0, 0.05, 2.0, 'K50_p2'), ('hybrid_sd30', 0.5, 0.05, 1.0, 'K100_p2')], 0.18600),
}
if 'baseline' in M:
    CONFIGS['baseline(0.17427)'] = ([('baseline', 0.0, 0.05, 0.0, 'K50_p3')] * 4, 0.17427)


def score(spec, sel):
    S = np.zeros_like(L)
    sels = [nv == 0, nv == 1, (nv >= 2) & (nv <= 3), nv >= 4]
    for s, (mk, wl, tau, wk, kk) in zip(sels, spec):
        a = (nv / (nv + tau)) * wl
        S[s] = M[mk][s] + (a[s])[:, None] * L[s] + wk * KM[kk][s]
    t = f1_topk(S[sel])
    return 2 * np.take_along_axis(Y[sel], t, 1).sum(1) / (5 + g[sel])


print('协议: 同主症近重复方子 Jaccard<0.5 的验证记录')
novel = mx_same < 0.5 - 1e-9
print('%-20s %10s %12s %12s %10s' % ('配置', '平台实际', '旧协议预测', '新协议预测', '新协议误差'))
for name, (spec, plat) in CONFIGS.items():
    old = score(spec, np.ones(m, bool)).mean()
    new = score(spec, novel).mean()
    print('%-20s %10.5f %12.5f %12.5f %+10.5f' % (name, plat, old, new, new - plat))
print()
print('阈值敏感性 (light配置):')
for thr in [0.40, 0.45, 0.50, 0.55, 0.60]:
    s = mx_same < thr - 1e-9
    v = score(CONFIGS['light (0.19119)'][0], s).mean()
    print('   J<%.2f: 子集占比 %.3f  多症状 %.3f  F1=%.5f' % (thr, s.mean(), (np.array([len(features[u]) for u in val_ids])[s] >= 2).mean(), v))
