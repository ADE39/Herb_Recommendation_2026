"""构建测试集信号缓存, 供平台A/B实验(exp/make_variant.py)秒级生成变体。

模型训练流程与solution.run完全一致(相同种子/线程数/确定性算法),
因此base配置重组出的提交文件与result_env_check/submission.csv逐位相同。
输出: exp/cache/test_signals.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import torch

import solution
from data import load_data, load_name_vectors

CACHE = Path(__file__).resolve().parent / 'cache'
KNN_VARIANTS = [(50, 3.0), (50, 2.0), (100, 2.0), (200, 2.0)]


def knn_rows(ret, uid, variants):
    """与Retrieval.knn_row数学等价, 但相似度排序只算一次, 同时产出多个(K,power)。"""
    syms = ret.features[uid]
    idf = ret.idf_list
    set_u = set(syms)
    sum_self = sum(idf[s] for s in syms)
    cand = {}
    for s in syms:
        for v in ret.sym2rec[s]:
            cand[v] = cand.get(v, 0) + 1
    sims = []
    for v in cand:
        vs = ret.sym_sets[v]
        inter = sum(idf[s] for s in vs & set_u)
        uni = sum_self + sum(idf[s] for s in vs) - inter
        sims.append((inter / uni, v))
    sims.sort(reverse=True)
    out = {}
    for K, power in variants:
        row = np.zeros(solution.NUM_HERB)
        for sim, v in sims[:K]:
            w = sim ** power
            if w <= 0:
                continue
            for i in ret.labels[v]:
                row[i] += w
        out[(K, power)] = row
    return out


def main():
    torch.set_num_threads(4)
    import random
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(True)

    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    train_ids = sorted(labels)
    test_ids = sorted(test)
    symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_bge = load_name_vectors(ROOT / 'features' / 'herb_bge.npz', herbs,
                                 'item_ids', 'herb_names')

    def make_features(ids):
        MH = np.zeros((len(ids), solution.NUM_SYM), dtype=np.float32)
        BG = np.zeros((len(ids), symptom_names.shape[1]), dtype=np.float32)
        for r, u in enumerate(ids):
            MH[r, features[u]] = 1.0
            BG[r] = symptom_names[features[u]].mean(0)
        return np.concatenate([MH, BG], 1)

    X_train = make_features(train_ids)
    X_test = make_features(test_ids)
    Y_train = np.zeros((len(train_ids), len(herbs)), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Y_train[r, sorted(labels[u])] = 1.0

    out = {}
    for spec in solution.MODEL_SPECS + solution.EXTRA_MODEL_SPECS:
        t0 = time.time()
        ctor = (lambda spec=spec: solution.make_model(spec['arch'], X_train.shape[1],
                                                      len(herbs), herb_bge))
        net, _ = solution.train_net(X_train, Y_train, spec['seed'], solution.EPOCHS,
                                    spec['symdrop'], verbose=False, ctor=ctor)
        out[f'model_{spec["name"]}'] = solution.predict(net, X_test)
        print(f'模型 {spec["name"]} 完成 ({time.time()-t0:.0f}s)', flush=True)

    t0 = time.time()
    ret = solution.Retrieval(features, labels, train_ids)
    n = len(test_ids)
    lookup = np.zeros((n, len(herbs)))
    n_vec = np.zeros(n, dtype=np.int64)
    knn = {k: np.zeros((n, len(herbs))) for k in KNN_VARIANTS}
    for r, u in enumerate(test_ids):
        row, cnt = ret.lookup_row(u)
        lookup[r] = row
        n_vec[r] = cnt
        for k, v in knn_rows(ret, u, KNN_VARIANTS).items():
            knn[k][r] = v
    out['L_log'] = np.log1p(lookup)
    out['n_vec'] = n_vec
    for (K, power), M in knn.items():
        out[f'knn_K{K}_p{power:g}'] = np.log1p(np.maximum(M, 0))
    out['test_ids'] = np.array(test_ids, dtype=np.int64)
    print(f'检索信号完成 ({time.time()-t0:.0f}s)', flush=True)

    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / 'test_signals.npz', **out)
    print('缓存已写入:', CACHE / 'test_signals.npz', flush=True)
    bands = [(n_vec == 0).sum(), (n_vec == 1).sum(), ((n_vec >= 2) & (n_vec <= 3)).sum(), (n_vec >= 4).sum()]
    print('测试集分段占比:', ['%.3f' % (b / n) for b in bands], flush=True)


if __name__ == '__main__':
    main()
