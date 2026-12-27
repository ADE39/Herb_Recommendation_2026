"""新方子协议工具箱。

协议(由平台分数反推并经4次事前/事后检验): 测试集处方在训练集中没有近重复
(同主症记录间处方Jaccard>=0.5)。本地评估时, 只在"同主症近重复方子Jaccard<0.5"
的验证记录上计分, 即可预测平台分数(误差约±0.002), 且与划分方式无关。
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def novel_max_jaccard(features, labels, train_ids, val_ids):
    """每条验证记录的处方与'同主症'训练记录处方的最大Jaccard(无同主症记录则为-1)。"""
    n, m = len(train_ids), len(val_ids)
    Ytr = np.zeros((n, 805), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Ytr[r, list(labels[u])] = 1.0
    Y = np.zeros((m, 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    gtr, g = Ytr.sum(1), Y.sum(1)
    inter = Y @ Ytr.T
    J = inter / (g[:, None] + gtr[None, :] - inter)
    same = np.array([features[u][0] for u in val_ids])[:, None] == \
        np.array([features[u][0] for u in train_ids])[None, :]
    mx = np.where(same, J, -1.0).max(1)
    mx[~same.any(1)] = -1.0
    return mx.astype(np.float32)


def unique_mask(features, labels, ids, thr=0.5):
    """训练记录自身的处方在训练集内是否有"同主症近重复"(Jaccard>=thr)。返回布尔数组(True=无近重复)。"""
    pos = {u: i for i, u in enumerate(ids)}
    n = len(ids)
    M = np.zeros((n, 805), dtype=np.float32)
    for i, u in enumerate(ids):
        M[i, list(labels[u])] = 1.0
    gs = M.sum(1)
    by = defaultdict(list)
    for u in ids:
        by[features[u][0]].append(u)
    uniq = np.ones(n, dtype=bool)
    for us in by.values():
        if len(us) < 2:
            continue
        idx = np.array([pos[u] for u in us])
        A = M[idx]
        inter = A @ A.T
        Jm = inter / (gs[idx][:, None] + gs[idx][None, :] - inter)
        np.fill_diagonal(Jm, 0.0)
        uniq[idx[Jm.max(1) >= thr]] = False
    return uniq


def idf_weights(features, train_ids):
    df = np.zeros(390)
    for u in train_ids:
        df[features[u]] += 1
    return (np.log((1 + len(train_ids)) / (1 + df)) + 1).tolist()


def knn_matrix(features, labels, train_ids, val_ids, variants=((50, 3.0), (50, 2.0), (100, 2.0), (200, 2.0)),
               dedup=None, log=print):
    """IDF加权Jaccard近邻投票。variants内共享相似度排序。
    dedup: None=按记录计票; 'exact'=同一处方只投一票; 'near'=与已投票近邻Jaccard>=0.5的跳过。
    返回 {(K,power): [n_val,805] 原始票数}。
    """
    idf = idf_weights(features, train_ids)
    sym_sets = {u: set(features[u]) for u in train_ids}
    pos = {u: i for i, u in enumerate(train_ids)}
    Ytr = np.zeros((len(train_ids), 805), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Ytr[r, list(labels[u])] = 1.0
    gtr = Ytr.sum(1)
    inv = defaultdict(list)
    for u in train_ids:
        for s in features[u]:
            inv[s].append(u)
    out = {v: np.zeros((len(val_ids), 805), dtype=np.float32) for v in variants}
    for r, uid in enumerate(val_ids):
        syms = features[uid]
        set_u = set(syms)
        sum_self = sum(idf[s] for s in syms)
        cand = set()
        for s in syms:
            cand.update(inv[s])
        sims = []
        for v in cand:
            vs = sym_sets[v]
            inter = sum(idf[s] for s in vs & set_u)
            uni = sum_self + sum(idf[s] for s in vs) - inter
            sims.append((inter / uni, v))
        sims.sort(reverse=True)
        for K, power in variants:
            row = out[(K, power)][r]
            voted = []
            for sim, v in sims[:K]:
                w = sim ** power
                if w <= 0:
                    continue
                if dedup == 'exact':
                    if any(labels[v] == labels[w_] for w_ in voted):
                        continue
                elif dedup == 'near':
                    lv, gv = labels[v], len(labels[v])
                    dup = False
                    for w_ in voted:
                        lw = labels[w_]
                        j = len(lv & lw) / (gv + len(lw) - len(lv & lw))
                        if j >= 0.5:
                            dup = True
                            break
                    if dup:
                        continue
                voted.append(v)
                for i in labels[v]:
                    row[i] += w
        if log and (r + 1) % 2000 == 0:
            log(f'  kNN {r + 1}/{len(val_ids)}')
    return out


def lookup_counts(features, labels, train_ids, val_ids, mode='record'):
    """按症状组合的药计数。mode: record=按记录计数; exact=每种不同处方只数一次。
    返回 (counts[n_val,805], n_vec); n_vec=该组合在训练侧的记录数(分段定义两种mode一致)。"""
    cnt = defaultdict(Counter)
    seen = defaultdict(set)
    nrec = Counter()
    for u in train_ids:
        k = tuple(sorted(features[u]))
        p = frozenset(labels[u])
        nrec[k] += 1
        if mode == 'exact':
            if p in seen[k]:
                continue
            seen[k].add(p)
        cnt[k].update(p)
    n = len(val_ids)
    C = np.zeros((n, 805))
    nv = np.zeros(n, dtype=np.int64)
    for r, u in enumerate(val_ids):
        k = tuple(sorted(features[u]))
        if k in cnt:
            for i, x in cnt[k].items():
                C[r, i] = x
            nv[r] = nrec[k]
    return C, nv
