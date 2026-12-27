"""实验34: 校准新方子协议的代理规则。

当前规则 R1: 同主症记录间处方Jaccard < t1 (t1=0.5)。对MLP系融合预测准确,
但高估 基线双塔(+0.005) 与 v3(+0.007, 含验证集选择偏差)。
候选规则 R2(t1,t2): 同主症J<t1 且 任意记录J<t2 —— 额外剔除跨症状的方子模板泄漏。
用已知的平台分数(light/heavy/baseline; v3因选择偏差仅作参考)拟合并检验。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
prefix, val_ids = all_train[:cut], all_train[cut:]
m = len(val_ids)
Ytr = np.zeros((len(prefix), 805), dtype=np.float32)
for r, u in enumerate(prefix):
    Ytr[r, list(labels[u])] = 1.0
Y = np.zeros((m, 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
gtr, g = Ytr.sum(1), Y.sum(1)
mx_any = np.zeros(m, dtype=np.float32)
for s in range(0, m, 1000):                      # 分块计算, 控制内存
    e = min(m, s + 1000)
    inter = Y[s:e] @ Ytr.T
    mx_any[s:e] = (inter / (g[s:e, None] + gtr[None, :] - inter)).max(1)
mx_same = np.load(CACHE / 'novel_mx_suffix.npy')
np.save(CACHE / 'novel_any_suffix.npy', mx_any)

z = np.load(CACHE / 'retr_suffix.npz')
nv = z['n_vec']
L = z['L_log'].astype(np.float32)
KM = {'K50_p3': np.log1p(np.maximum(z['K50p3'], 0)).astype(np.float32),
      'K50_p2': np.log1p(np.maximum(z['K50p2'], 0)).astype(np.float32),
      'K100_p2': np.log1p(np.maximum(z['K100p2'], 0)).astype(np.float32)}
M = {k: np.load(CACHE / f'{k}_suffix.npy').astype(np.float32)
     for k in ['mlp', 'symdrop30', 'symdrop15', 'deep', 'hybrid', 'hybrid_sd30', 'baseline']}
CONFIGS = [
    ('light', [('mlp', 1.0, 0.05, 1.5, 'K50_p3'), ('mlp', 1.0, 0.5, 1.5, 'K50_p3'),
               ('symdrop30', 2.0, 5.0, 1.0, 'K50_p2'), ('symdrop30', 1.0, 5.0, 1.0, 'K100_p2')], 0.19119),
    ('heavy', [('symdrop30', 4.0, 0.05, 0.5, 'K50_p3'), ('symdrop30', 16.0, 0.05, 1.5, 'K100_p2'),
               ('symdrop15', 8.0, 2.0, 0.5, 'K100_p2'), ('mlp', 4.0, 2.0, 0.75, 'K50_p2')], 0.18701),
    ('baseline', [('baseline', 0, 0.5, 0, 'K50_p3')] * 4, 0.17427),
    ('v3', [('deep', 0, 0.05, 1.5, 'K50_p3'), ('deep', 2, 0.05, 1, 'K50_p3'),
            ('hybrid', 0, 0.05, 2, 'K50_p2'), ('hybrid_sd30', 0.5, 0.05, 1, 'K100_p2')], 0.18600),
]
F1 = {}
for name, spec, plat in CONFIGS:
    S = np.zeros_like(L)
    for sel, (mk, wl, tau, wk, kk) in zip([nv == 0, nv == 1, (nv >= 2) & (nv <= 3), nv >= 4], spec):
        a = (nv / (nv + tau)) * wl
        S[sel] = M[mk][sel] + (a[sel])[:, None] * L[sel] + wk * KM[kk][sel]
    hit = np.take_along_axis(Y, f1_topk(S), 1).sum(1)
    F1[name] = 2 * hit / (5 + g)

print('R1 (仅同主症阈值):')
for t1 in [0.45, 0.5, 0.55]:
    s = mx_same < t1 - 1e-9
    print('  t1=%.2f 占%.3f | ' % (t1, s.mean()) + '  '.join('%s %.5f(%+.4f)' % (n, F1[n][s].mean(), F1[n][s].mean() - p) for n, _, p in CONFIGS))
print('R2 (同主症t1 且 任意记录t2), 目标=light/heavy/baseline三项误差平方和:')
best = None
for t1 in [0.5, 0.55, 0.6]:
    for t2 in [0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.01]:
        s = (mx_same < t1 - 1e-9) & (mx_any < t2 - 1e-9)
        err = {n: F1[n][s].mean() - p for n, _, p in CONFIGS}
        obj = sum(err[n] ** 2 for n in ['light', 'heavy', 'baseline'])
        if best is None or obj < best[0]:
            best = (obj, t1, t2, s.copy(), dict(err))
_, t1, t2, s, err = best
print('  最优 t1=%.2f t2=%.2f 占%.3f | ' % (t1, t2, s.mean()) + '  '.join('%s %+.4f' % (n, e) for n, e in err.items()))
for t2 in [0.7, 0.75, 0.8, 0.85]:
    s2 = (mx_same < 0.5 - 1e-9) & (mx_any < t2 - 1e-9)
    e = {n: F1[n][s2].mean() - p for n, _, p in CONFIGS}
    print('  t1=0.50 t2=%.2f 占%.3f | ' % (t2, s2.mean()) + '  '.join('%s %+.4f' % (n, v) for n, v in e.items()))
