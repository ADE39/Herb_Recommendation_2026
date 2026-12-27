"""实验23: 文档去偏的计数估计 (针对跨文档漂移), 三个切分点复检。(向量化版)

假设: 原始经验频次被同组合下的高频文档主导; 测试文档风格不同 -> 漂移。
做法: 按ID块(近似文档)归一化——equal: 每个块在同一组合内总权重相等;
sqrt: 块权重按记录数的平方根增长。若去偏后查表F1在多个切分点稳定提升,
则漂移机制确认, 可并入主方案。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, load_all

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)


def run_cut(cut_frac, blocks):
    cut = int(len(all_train) * cut_frac)
    prefix, val_ids = all_train[:cut], all_train[cut:]
    Ytr = np.zeros((len(prefix), 805), dtype=np.float32)
    for r, u in enumerate(prefix):
        Ytr[r, list(labels[u])] = 1.0
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    g = Y.sum(1)
    combo_of = {}
    cid = np.zeros(len(prefix), dtype=np.int64)
    for r, u in enumerate(prefix):
        cid[r] = combo_of.setdefault(tuple(sorted(features[u])), len(combo_of))
    val_cid = np.array([combo_of.get(tuple(sorted(features[u])), -1) for u in val_ids])
    m = val_cid >= 0
    print('切分%d%% 基线: ' % (cut_frac * 100), end='', flush=True)

    def score(table):            # table: [n_combo, 805]
        top = f1_topk(table[val_cid[m]])
        hit = np.take_along_axis(Y[m], top, 1).sum(1)
        return (2 * hit / (5 + g[m])).mean()

    # 基线: 原始计数
    base = np.zeros((len(combo_of), 805), dtype=np.float32)
    np.add.at(base, cid, Ytr)
    b0 = score(base)
    print('%.4f' % b0, flush=True)
    for block in blocks:
        bid = np.arange(len(prefix)) // block
        pair, inv = np.unique(cid * (len(prefix) // block + 2) + bid, return_inverse=True)
        M = np.zeros((len(pair), 805), dtype=np.float32)
        np.add.at(M, inv, Ytr)
        csum = M.sum(1)                                  # 每个(组合,块)的记录数
        pcombo = pair // (len(prefix) // block + 2)
        for mode in ['equal', 'sqrt']:
            table = np.zeros_like(base)
            for c in np.unique(pcombo):
                rows = np.nonzero(pcombo == c)[0]
                cb = csum[rows]
                w = cb.sum() / (len(rows) * cb) if mode == 'equal' else np.sqrt(cb.sum() / cb)
                table[c] = (M[rows] * w[:, None]).sum(0)
            f = score(table)
            print('   块=%-3d %-5s %.4f (%+.4f)' % (block, mode, f, f - b0), flush=True)


for cf in [0.8, 0.6, 0.4]:
    run_cut(cf, [20, 50, 150])
