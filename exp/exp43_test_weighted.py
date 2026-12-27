"""实验43: 按"测试集构成"给验证记录加权后, 重新比较各候选方案。

测试集并非训练集的随机抽样: 心悸/胸闷/食欲不振等症状有50%-78%落在测试集, 多症状记录34.4% vs 29.1%,
薄数据症状记录19.2% vs 10.9%。本地验证集(训练集的随机10%)构成与训练集相同, 因此之前的模型/权重选择
是在训练集构成上做的。本实验用重要性权重 w = p_test(主症)/p_val(主症) x 多症状比例修正,
在新方子协议下比较: 线上配置、各单模型、集成, 以及检索项的整体缩放。
划分A(随机10%)。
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
_, val_ids = split_train(labels, ratio=0.1, seed=2026)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
z = np.load(CACHE / 'retr_seed2026_0.1.npz')
L, nv = z['L_log'], z['n_vec']
KM = {(K, p): np.load(CACHE / f'knn_K{K}_p{p}_idf1_seed2026.npy') for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
bands = np.zeros(len(val_ids), dtype=np.int64)
bands[nv == 1] = 1
bands[(nv >= 2) & (nv <= 3)] = 2
bands[nv >= 4] = 3
BANDS = [(1.0, 0.05, 1.5, 50, 3.0), (1.0, 0.5, 1.5, 50, 3.0), (2.0, 5.0, 1.0, 50, 2.0), (1.0, 5.0, 1.0, 100, 2.0)]
names = sorted(p.stem[7:] for p in CACHE.glob('sweepA_*.npy') if 'tower' not in p.stem)
S = {n: np.load(CACHE / f'sweepA_{n}.npy').astype(np.float32) for n in names}

# 重要性权重: 主症分布比(拉普拉斯平滑) x 多症状比例修正
ct, cv = np.zeros(390), np.zeros(390)
for u in test:
    ct[test[u][0]] += 1
for u in val_ids:
    cv[features[u][0]] += 1
pt, pv = (ct + 5) / (ct.sum() + 5 * 390), (cv + 5) / (cv.sum() + 5 * 390)
multi = np.array([len(features[u]) >= 2 for u in val_ids])
mt = np.mean([len(test[u]) >= 2 for u in test])
mv = multi.mean()
w = np.array([pt[features[u][0]] / pv[features[u][0]] for u in val_ids]) * np.where(multi, mt / mv, (1 - mt) / (1 - mv))
w /= w[novel].mean()
wn = w[novel]
Yn, gn = Y[novel], Y[novel].sum(1)


def f1s(M):
    """返回 (未加权F1, 测试构成加权F1)。"""
    f = 2 * np.take_along_axis(Yn, f1_topk(M[novel]), 1).sum(1) / (5 + gn)
    return f.mean(), (wn * f).sum() / wn.sum()


def blend(M, rs=1.0):
    out = np.zeros_like(L)
    for b, (wl, tau, wk, K, p) in enumerate(BANDS):
        sel = bands == b
        a = nv[sel] / (nv[sel] + tau) * wl
        out[sel] = M[sel] + a[:, None] * L[sel] + rs * wk * KM[(K, p)][sel]
    return out


def zavg(ns):
    Z = sum((S[n] - S[n].mean(1, keepdims=True)) / (S[n].std(1, keepdims=True) + 1e-6) for n in ns) / len(ns)
    return Z * S['base'].std(1, keepdims=True).mean()


light = np.where((bands <= 1)[:, None], S['sd0'], S['base'])       # 线上配置的模型分量
print('验证新方子 %d 条 | 加权后: 多症状记录权重占比 %.1f%% (未加权 %.1f%%, 测试集 %.1f%%)' % (
    novel.sum(), 100 * wn[multi[novel]].sum() / wn.sum(), 100 * multi[novel].mean(), 100 * mt))
cands = [('线上配置(融合)', blend(light)), ('base 纯', S['base']), ('base +融合', blend(S['base']))]
cands += [(n + ' 纯', S[n]) for n in ['mh_only', 'wide', 'sd50', 'sd0', 't09', 'drop5']]
cands += [('28成员z平均 纯', zavg(names)), ('28成员z平均 +融合', blend(zavg(names)))]
print()
print('%-24s %9s %12s' % ('候选', '未加权', '测试构成加权'))
for fw, fu, nm in sorted(((f1s(M)[1], f1s(M)[0], nm) for nm, M in cands), reverse=True):
    print('%-24s %.5f     %.5f' % (nm, fu, fw))
print()
print('线上配置中检索项(查表+kNN)整体缩放: ')
for rs in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
    fu, fw = f1s(blend(light, rs))
    print('   x%.2f: 未加权 %.5f  测试构成加权 %.5f' % (rs, fu, fw))
