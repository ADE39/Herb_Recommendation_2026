"""研究报告用: 消融表 —— 线上配置各分量的贡献 (划分A 新方子协议, 4组种子的均值与标准差)。

同时报告按"测试集构成"加权后的分数 (权重定义与 exp43 相同: 主症分布比 x 多症状比例修正, 只用测试输入)。
只使用训练标签与验证集自身的标签, 不涉及测试标签。
用法: .venv/Scripts/python.exe -X utf8 report/ablation.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp'))
sys.stdout.reconfigure(encoding='utf-8')
from data import split_train, load_data
from framework import f1_topk
from configs import MLP_FAMILY
from seedens_compose import bands_of, BANDS, ROLES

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

# 测试集构成权重 (与 exp43 相同)
ct, cv = np.zeros(390), np.zeros(390)
for u in test:
    ct[test[u][0]] += 1
for u in val_ids:
    cv[features[u][0]] += 1
pt, pv = (ct + 5) / (ct.sum() + 5 * 390), (cv + 5) / (cv.sum() + 5 * 390)
multi = np.array([len(features[u]) >= 2 for u in val_ids])
mt, mv = np.mean([len(test[u]) >= 2 for u in test]), multi.mean()
w = np.array([pt[features[u][0]] / pv[features[u][0]] for u in val_ids]) * np.where(multi, mt / mv, (1 - mt) / (1 - mv))
wn = (w / w[novel].mean())[novel]
Yn, gn = Y[novel], Y[novel].sum(1)


def f1s(M):
    f = 2 * np.take_along_axis(Yn, f1_topk(M[novel]), 1).sum(1) / (5 + gn)
    return f.mean(), (wn * f).sum() / wn.sum()


def parts(M, rs=1.0, use_counts=True, use_knn=True):
    """按分段把 模型分量 + rs*(查表计数项) + rs*(近邻投票项) 相加。"""
    out = np.zeros_like(L)
    for b, (wl, tau, wk, K, p) in enumerate(BANDS):
        sel = bands == b
        a = nv[sel] / (nv[sel] + tau) * wl
        out[sel] = M[sel] + rs * (a[:, None] * L[sel] if use_counts else 0) + rs * (wk * KM[(K, p)][sel] if use_knn else 0)
    return out


Ld = lambda name: np.load(CACHE / name)
pairs = {
    'prodA': {'mlp': Ld('seedens_A_prodA_mlp.npy'), 'sd30': Ld('sweepA_base.npy')},
    's7': {'mlp': Ld('seedens_A_s7_mlp.npy'), 'sd30': Ld('seedens_A_s7_sd30.npy')},
    's2027': {'mlp': Ld('seedens_A_s2027_mlp.npy'), 'sd30': Ld('seedens_A_s2027_sd30.npy')},
    'p12': {'mlp': Ld('sweepA_sd0.npy'), 'sd30': Ld('sweepA_base.npy')},
}


def two_model(run):
    return np.where((bands <= 1)[:, None], run['mlp'], run['sd30'])


rows = [
    ('纯 mlp 模型 (SymDropout=0)', lambda r: r['mlp']),
    ('纯 symdrop30 模型 (SymDropout=0.3)', lambda r: r['sd30']),
    ('双模型分段, 无检索项', two_model),
    ('symdrop30 + 查表计数 + 近邻投票 (不换模型)', lambda r: parts(r['sd30'])),
    ('双模型分段 + 仅查表计数', lambda r: parts(two_model(r), use_knn=False)),
    ('双模型分段 + 仅近邻投票', lambda r: parts(two_model(r), use_counts=False)),
    ('线上配置: 双模型分段 + 查表计数 + 近邻投票', lambda r: parts(two_model(r))),
    ('线上配置, 检索项 x0.75', lambda r: parts(two_model(r), 0.75)),
    ('线上配置, 检索项 x1.25', lambda r: parts(two_model(r), 1.25)),
]
names = sorted(n for n in MLP_FAMILY if (CACHE / f'sweepA_{n}.npy').exists())      # 只用 28 个结构/正则配置, 不含知识图谱与冷启动实验
S = {n: Ld(f'sweepA_{n}.npy').astype(np.float32) for n in names}
base_sd = Ld('sweepA_base.npy')


def zavg():
    Z = sum((S[n] - S[n].mean(1, keepdims=True)) / (S[n].std(1, keepdims=True) + 1e-6) for n in names) / len(names)
    return Z * base_sd.std(1, keepdims=True).mean()


print('划分A 新方子 %d 条 | 成员对: %s | 28成员 = 扫描缓存中的 %d 个配置' % (novel.sum(), ', '.join(pairs), len(names)))
print('%-44s %-14s %-14s' % ('配置', '未加权', '测试构成加权'))
for name, fn in rows:
    res = np.array([f1s(fn(r)) for r in pairs.values()])
    print('%-44s %.4f±%.4f   %.4f±%.4f' % (name, res[:, 0].mean(), res[:, 0].std(ddof=1), res[:, 1].mean(), res[:, 1].std(ddof=1)))
for name, M in [('%d 成员 z 平均 (纯)' % len(names), zavg()), ('%d 成员 z 平均 + 检索项' % len(names), parts(zavg()))]:
    u, wt = f1s(M)
    print('%-44s %.4f          %.4f' % (name, u, wt))
