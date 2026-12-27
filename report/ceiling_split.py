"""研究报告用: 单症状 / 多症状记录分开看 —— 模型得分 与 留一预言机上界。

(1) 划分A的新方子验证记录: 4组种子的生产配方成员(固定60轮), 分别给出
    纯 symdrop30 模型 与 线上配置(双模型分段 + 查表/kNN) 在单症状、多症状记录上的 F1@5, 报告 4 组的均值与标准差;
(2) 全训练集无近重复记录总体(11724条): 按主症分组的留一预言机(同组其余>=10条), 分单症状、多症状两栏。
只使用训练标签与验证集自身的标签, 不涉及测试标签。
用法: .venv/Scripts/python.exe -X utf8 report/ceiling_split.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp'))
sys.stdout.reconfigure(encoding='utf-8')
from data import split_train, load_data
from framework import f1_topk
from seedens_compose import pair_score, retrieval

CACHE = ROOT / 'exp' / 'cache'
features, labels, test, herbs, symptoms = load_data(ROOT / 'data')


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
            order = np.lexsort((-prior_rank, -(cnt - Y[r])))
            rows.append(r)
            scores.append(2 * Y[r, order[:5]].sum() / (5 + Y[r].sum()))
    return np.array(rows, dtype=np.int64), np.array(scores)


def strata(ids, rows):
    one = np.array([r for r in rows if len(features[ids[r]]) == 1])
    multi = np.array([r for r in rows if len(features[ids[r]]) >= 2])
    return one, multi


print('== (1) 划分A 新方子验证记录: 4组种子(生产配方, 固定60轮) ==')
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
Y = dense(val_ids)
rows = np.where(novel)[0]
z = np.load(CACHE / 'retr_seed2026_0.1.npz')
knn = {(K, p): np.load(CACHE / f'knn_K{K}_p{p}_idf1_seed2026.npy') for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
R, bands = retrieval(z['L_log'], z['n_vec'], knn)
L = lambda name: np.load(CACHE / name)
pairs = {
    'prodA': {'mlp': L('seedens_A_prodA_mlp.npy'), 'sd30': L('sweepA_base.npy')},
    's7': {'mlp': L('seedens_A_s7_mlp.npy'), 'sd30': L('seedens_A_s7_sd30.npy')},
    's2027': {'mlp': L('seedens_A_s2027_mlp.npy'), 'sd30': L('seedens_A_s2027_sd30.npy')},
    'p12': {'mlp': L('sweepA_sd0.npy'), 'sd30': L('sweepA_base.npy')},
}
one, multi = strata(val_ids, rows)
print('新方子 %d 条: 单症状 %d 条 (平均 %.2f 味药), 多症状 %d 条 (平均 %.2f 味药)' % (
    len(rows), len(one), Y[one].sum(1).mean(), len(multi), Y[multi].sum(1).mean()))
acc = defaultdict(list)
for tag, run in pairs.items():
    pure, online = run['sd30'], pair_score(run, bands) + R
    acc['纯模型-全部'].append(f1_rows(pure, Y, rows).mean())
    acc['纯模型-单症状'].append(f1_rows(pure, Y, one).mean())
    acc['纯模型-多症状'].append(f1_rows(pure, Y, multi).mean())
    acc['线上-全部'].append(f1_rows(online, Y, rows).mean())
    acc['线上-单症状'].append(f1_rows(online, Y, one).mean())
    acc['线上-多症状'].append(f1_rows(online, Y, multi).mean())
    print('  %-6s 纯模型 全部 %.4f | 单 %.4f | 多 %.4f   线上配置 全部 %.4f | 单 %.4f | 多 %.4f' % (
        tag, acc['纯模型-全部'][-1], acc['纯模型-单症状'][-1], acc['纯模型-多症状'][-1],
        acc['线上-全部'][-1], acc['线上-单症状'][-1], acc['线上-多症状'][-1]))
    if tag == 'prodA':
        for nm, rr in [('单症状', one), ('多症状', multi)]:
            hits = np.take_along_axis(Y[rr], f1_topk(online[rr]), 1).sum(1)
            print('         线上配置在%s记录上平均命中 %.3f/5' % (nm, hits.mean()))
for k in ['纯模型-全部', '纯模型-单症状', '纯模型-多症状', '线上-全部', '线上-单症状', '线上-多症状']:
    print('%-14s 4组均值 %.4f  标准差 %.4f' % (k, np.mean(acc[k]), np.std(acc[k], ddof=1)))

print('\n== (2) 全训练集无近重复记录总体: 按主症留一预言机(同组其余>=10条) ==')
all_train = sorted(labels)
rows_u = np.where(np.load(CACHE / 'uniq_full_train.npy'))[0]
Yu = dense(all_train)
freq = Yu.sum(0)
G = np.zeros_like(Yu)
G[:, np.argsort(-freq, kind='stable')[:5]] = np.arange(5, 0, -1)
one_u, multi_u = strata(all_train, rows_u)
for nm, rr in [('全部', rows_u), ('单症状', one_u), ('多症状', multi_u)]:
    groups = defaultdict(list)
    for r in rr:
        groups[features[all_train[r]][0]].append(r)
    o, sc = loo_oracle(groups, Yu, freq, 10)
    print('%s: %d条 (占%.1f%%) | 全局高频Top-5 %.4f | 留一预言机 %.4f (覆盖%.0f%%) | 平均%.2f味药' % (
        nm, len(rr), 100.0 * len(rr) / len(rows_u), f1_rows(G, Yu, rr).mean(), sc.mean(),
        100.0 * len(o) / len(rr), Yu[rr].sum(1).mean()))
