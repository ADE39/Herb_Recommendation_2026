"""实验39: 症状→新方子的可达上界 —— 条件边际分布的"留一预言机"。

(1) 验证集内: 把新方子验证记录按主症分组, 对每条记录用"同组其余记录"的药味边际计数选Top-5
    (即假设已完美估计 P(药 | 主症, 新方子)), 与模型、全局高频Top-5在同一批记录上对比。
(2) 全训练集内的"无近重复记录"总体(11724条, 与新方子同分布且样本大): 同样的留一预言机,
    给出只看主症/只看症状组合时的上界估计。
划分A(随机10%)与划分B(后缀20%)分别报告。
"""
import sys
from collections import defaultdict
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
all_train = sorted(labels)


def dense(ids):
    Y = np.zeros((len(ids), 805), dtype=np.float32)
    for r, u in enumerate(ids):
        Y[r, list(labels[u])] = 1.0
    return Y


def f1_rows(S, Y, rows):
    rows = np.asarray(rows, dtype=np.int64)
    return 2 * np.take_along_axis(Y[rows], f1_topk(S[rows]), 1).sum(1) / (5 + Y[rows].sum(1))


def loo_oracle(groups, Y, prior_rank, min_others):
    """逐记录留一: 用同组其余记录的计数选Top-5; 并列按全局频次打破。返回(行号, F1)。"""
    rows, scores = [], []
    for g in groups.values():
        if len(g) - 1 < min_others:
            continue
        cnt = Y[g].sum(0)
        for r in g:
            order = np.lexsort((-prior_rank, -(cnt - Y[r])))      # 主键: 计数降序; 次键: 全局频次降序
            rows.append(r)
            scores.append(2 * Y[r, order[:5]].sum() / (5 + Y[r].sum()))
    return np.array(rows, dtype=np.int64), np.array(scores)


def group_by(ids, rows, keyfn):
    groups = defaultdict(list)
    for r in rows:
        groups[keyfn(ids[r])].append(r)
    return groups


def model_f1(S, Y, rows):
    return '—' if S is None else '%.4f' % f1_rows(S, Y, rows).mean()


def report(tag, ids, rows, Y, S, min_list):
    """S=None 表示没有该总体的模型分数(只报告预言机与高频基线)。"""
    freq = Y.sum(0)
    G = np.zeros_like(Y)
    G[:, np.argsort(-freq, kind='stable')[:5]] = np.arange(5, 0, -1)
    print('   [%s] %d 条 | 模型 %s | 该总体自身高频Top-5 %.5f' % (
        tag, len(rows), model_f1(S, Y, rows), f1_rows(G, Y, rows).mean()))
    for gname, keyfn in [('主症', lambda u: features[u][0]), ('精确症状组合', lambda u: tuple(sorted(features[u])))]:
        groups = group_by(ids, rows, keyfn)
        sizes = np.array([len(g) for g in groups.values()])
        line = '      按%s分组(%d组, 最大组%d条):' % (gname, len(groups), sizes.max())
        for m in min_list:
            rr, sc = loo_oracle(groups, Y, freq, m)
            if len(rr):
                line += '  其余>=%d: 预言机%.4f/模型%s/高频%.4f(覆盖%.0f%%)' % (
                    m, sc.mean(), model_f1(S, Y, rr), f1_rows(G, Y, rr).mean(), 100.0 * len(rr) / len(rows))
        print(line, flush=True)


# ---------- (1) 验证集内的新方子 ----------
SPLITS = {
    'A': (split_train(labels, ratio=0.1, seed=2026), 'novel_mx_seed2026.npy', 'mlp_symdrop0.3_val.npy'),
    'B': ((all_train[:int(len(all_train) * 0.8)], all_train[int(len(all_train) * 0.8):]),
          'novel_mx_suffix.npy', 'symdrop30_suffix.npy'),
}
for sp, ((train_ids, val_ids), mxf, sf) in SPLITS.items():
    novel = np.load(CACHE / mxf) < 0.5 - 1e-9
    Y = dense(val_ids)
    print('划分%s 新方子验证记录:' % sp)
    report('新方子', val_ids, np.where(novel)[0], Y, np.load(CACHE / sf).astype(np.float32), (10, 30))
    print(flush=True)

# ---------- (2) 全训练集内的无近重复记录总体 ----------
uniq = np.load(CACHE / 'uniq_full_train.npy')
rows = np.where(uniq)[0]
print('全训练集无近重复记录总体(与验证新方子同定义; 样本大, 上界估计更精确; 无样本外模型分数):')
report('无近重复', all_train, rows, dense(all_train), None, (10, 30, 100, 300))
