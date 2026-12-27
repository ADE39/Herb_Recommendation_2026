"""实验25: F1加权计数 (新机制) —— 按q_i=E[1[i∈G]/(5+|G|)|S]而非p_i排序。

F1@5 = Σ_{i∈Top5} 2·1[i∈G]/(5+|G|): 小方子里的命中价值是大方子的近3倍。
此前所有信号(查表/近邻/BCE模型)都按命中概率p_i优化。本实验把查表与
近邻投票的计数权重改为 (5+g)^-alpha (alpha=0即原方法, alpha=1即理论最优权重),
在三个后缀切分点上评估纯查表的F1。
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, load_all

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
ALPHAS = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def run_cut(cut_frac):
    cut = int(len(all_train) * cut_frac)
    prefix, val_ids = all_train[:cut], all_train[cut:]
    cid = {}
    pc = np.zeros(len(prefix), dtype=np.int64)
    for r, u in enumerate(prefix):
        pc[r] = cid.setdefault(tuple(sorted(features[u])), len(cid))
    vc = np.array([cid.get(tuple(sorted(features[u])), -1) for u in val_ids])
    m = vc >= 0
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    g = Y.sum(1)
    Ytr = np.zeros((len(prefix), 805), dtype=np.float32)
    for r, u in enumerate(prefix):
        Ytr[r, list(labels[u])] = 1.0
    gtr = np.array([len(labels[u]) for u in prefix], dtype=np.float32)
    sizes = gtr[m][vc[m]] if False else None
    print('切分%d%% (匹配记录%d条):' % (cut_frac * 100, m.sum()), flush=True)
    res = {}
    for a in ALPHAS:
        w = (5.0 + gtr) ** (-a)
        table = np.zeros((len(cid), 805), dtype=np.float64)
        np.add.at(table, pc, Ytr * w[:, None])
        top = f1_topk(table[vc[m]])
        hit = np.take_along_axis(Y[m], top, 1).sum(1)
        f1 = 2 * hit / (5 + g[m])
        res[a] = f1.mean()
        print('   alpha=%-4g 纯查表 F1@5=%.5f (%+.5f vs 原方法)  平均命中=%.3f' % (
            a, f1.mean(), f1.mean() - res[0.0], hit.mean()), flush=True)
    # 分段看 n>=4 段(测试集占73.5%)
    nvec = np.bincount(pc, minlength=len(cid))[vc]
    big = m & (nvec >= 4)
    line = '   n>=4段:'
    for a in ALPHAS:
        w = (5.0 + gtr) ** (-a)
        table = np.zeros((len(cid), 805), dtype=np.float64)
        np.add.at(table, pc, Ytr * w[:, None])
        top = f1_topk(table[vc[big]])
        f1 = 2 * np.take_along_axis(Y[big], top, 1).sum(1) / (5 + g[big])
        line += '  a%g:%.5f' % (a, f1.mean())
    print(line, flush=True)


for cf in [0.8, 0.6, 0.4]:
    run_cut(cf)
