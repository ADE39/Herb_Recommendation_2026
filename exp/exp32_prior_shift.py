"""实验32: 先验偏移修正 —— 把"全体记录分布"的模型分数校正到"无近重复方子分布"。

新方子更长更分散, 热门药(甘草/杏仁/当归)出现率更低。模型按全体记录训练,
系统性高估这些药。修正: S' = S + beta * log( p_uniq(h) / p_all(h) )
  (a) 全局: p 为各药在训练记录中的出现率
  (b) 按主症: p 为"首位症状相同的训练记录"中的出现率, 按组大小收缩
在两个独立划分(A=随机10%, B=后缀80%)的新方子验证记录上评估。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from collections import defaultdict
from data import split_train
from framework import f1_topk, load_all
from novelkit import unique_mask

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)


def split(name):
    if name == 'A':
        tr, va = split_train(labels, ratio=0.1, seed=2026)
        S = np.load(CACHE / 'mlp_symdrop0.3_val.npy').astype(np.float32)
    else:
        cut = int(len(all_train) * 0.8)
        tr, va = all_train[:cut], all_train[cut:]
        S = np.load(CACHE / 'symdrop30_suffix.npy').astype(np.float32)
    Y = np.zeros((len(va), 805), dtype=np.float32)
    for r, u in enumerate(va):
        Y[r, list(labels[u])] = 1.0
    return tr, va, S, Y


for name in ['A', 'B']:
    tr, va, S, Y = split(name)
    uniq = unique_mask(features, labels, tr)
    pos = {u: i for i, u in enumerate(tr)}
    pa = np.zeros(805); pu = np.zeros(805)
    for u in tr:
        pa[list(labels[u])] += 1
    for u in tr:
        if uniq[pos[u]]:
            pu[list(labels[u])] += 1
    pa /= len(tr)
    pu /= uniq.sum()
    # 按主症的出现率
    ca, cu = defaultdict(lambda: np.zeros(805)), defaultdict(lambda: np.zeros(805))
    na, nu = defaultdict(float), defaultdict(float)
    for u in tr:
        c = features[u][0]
        ca[c][list(labels[u])] += 1
        na[c] += 1
        if uniq[pos[u]]:
            cu[c][list(labels[u])] += 1
            nu[c] += 1
    chief = np.array([features[u][0] for u in va])
    eps = 0.5
    g_shift = np.log((pu + eps / uniq.sum()) / (pa + eps / len(tr)))
    c_shift = np.stack([np.log(((cu[c] + eps) / (nu[c] + 1.0)) / ((ca[c] + eps) / (na[c] + 1.0)))
                        if c in na else np.zeros(805) for c in range(390)])
    shrink = np.array([nu[c] / (nu[c] + 20.0) if c in nu else 0.0 for c in range(390)])

    def f1n(X, sel):
        t = f1_topk(X[sel])
        return (2 * np.take_along_axis(Y[sel], t, 1).sum(1) / (5 + Y[sel].sum(1))).mean()

    mx = np.load(CACHE / 'novel_mx_suffix.npy') if name == 'B' else None
    if mx is None:
        from novelkit import novel_max_jaccard
        mx = novel_max_jaccard(features, labels, tr, va)
    novel = mx < 0.5 - 1e-9
    print('划分%s: 无近重复训练记录 %.1f%% | 新方子验证 %d 条 | 基线(纯symdrop30) %.5f' % (
        name, 100 * uniq.mean(), novel.sum(), f1n(S, novel)))
    top = np.argsort(-np.abs(g_shift))[:6]
    print('   全局偏移最大的药: ' + '  '.join('%s(%+.2f)' % (herbs[i], g_shift[i]) for i in top))
    for b in [0.25, 0.5, 1.0, 1.5, 2.0]:
        print('   (a)全局偏移 beta=%.2f: %.5f (%+.5f)   (b)按主症偏移: %.5f (%+.5f)' % (
            b, f1n(S + b * g_shift, novel), f1n(S + b * g_shift, novel) - f1n(S, novel),
            f1n(S + (b * shrink[chief])[:, None] * c_shift[chief], novel),
            f1n(S + (b * shrink[chief])[:, None] * c_shift[chief], novel) - f1n(S, novel)), flush=True)
    print()
