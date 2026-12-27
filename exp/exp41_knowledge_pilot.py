"""知识试点: 在"薄数据症状"验证记录上, 比较纯知识开方与模型。

用法:
  python exp/exp41_knowledge_pilot.py sample   # 抽样并打印(只有症状, 不含标签/模型预测), 写 exp/kp_sample.json
  python exp/exp41_knowledge_pilot.py eval     # 读取 exp/kp_preds.json, 与模型对比
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
EXP = Path(__file__).resolve().parent
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)                      # 划分B: 后缀20%作验证
tr, va = all_train[:cut], all_train[cut:]
cs = np.zeros(390, dtype=int)
for u in tr:
    cs[features[u]] += 1
THIN = 60
mode = sys.argv[1] if len(sys.argv) > 1 else 'sample'

if mode == 'sample':
    rng = np.random.default_rng(41)
    pool = [u for u in va if any(cs[s] <= THIN for s in features[u])]
    pick = sorted(rng.choice(pool, 220, replace=False).tolist())
    json.dump(pick, open(EXP / 'kp_sample.json', 'w'))
    print('验证集含薄数据症状(训练<=%d条)的记录 %d 条, 抽样 %d 条' % (THIN, len(pool), len(pick)))
    print('药词表(ID:名):')
    for a in range(0, 805, 40):
        print('  ' + ' '.join('%d%s' % (h, herbs[h]) for h in range(a, min(a + 40, 805))))
    print()
    print('样本(序号: 症状[训练条数]):')
    for i, u in enumerate(pick):
        print('%d: %s' % (i, '+'.join('%s[%d]' % (symptoms[s], cs[s]) for s in features[u])))
else:
    pick = json.load(open(EXP / 'kp_sample.json'))
    preds = json.load(open(EXP / 'kp_preds.json', encoding='utf-8'))
    name2id = {n: h for h, n in enumerate(herbs)}
    S = np.load(CACHE / 'symdrop30_suffix.npy').astype(np.float32)
    pos = {u: i for i, u in enumerate(va)}
    freq = np.zeros(805)
    for u in tr:
        freq[list(labels[u])] += 1
    g5 = np.argsort(-freq, kind='stable')[:5]
    rows = [pos[u] for u in pick]
    Y = np.zeros((len(rows), 805), dtype=np.float32)
    for r, i in enumerate(rows):
        Y[r, list(labels[va[i]])] = 1.0
    g = 5 + Y.sum(1)
    K = np.full((len(rows), 805), -1e9, dtype=np.float32)
    miss = 0
    for r, u in enumerate(pick):
        for n in preds[str(r)].split():
            if n in name2id:
                K[r, name2id[n]] = 1.0
            else:
                miss += 1
    top = lambda A: np.take_along_axis(Y, f1_topk(A), 1).sum(1)
    fk, fm, fg = (2 * top(K) / g).mean(), (2 * top(S[rows]) / g).mean(), (2 * top(np.tile(-np.arange(805), (len(rows), 1)) * 0 + (np.argsort(-freq, kind='stable') == -1)) / g).mean()
    G = np.zeros_like(K); G[:, g5] = 1.0
    fg = (2 * top(G) / g).mean()
    hk, hm = top(K), top(S[rows])
    d = 2 * (hk - hm) / g
    print('样本 %d 条 (词表外药名 %d 个) | 平均真实药味数 %.2f' % (len(rows), miss, (g - 5).mean()))
    print('纯知识开方 F1 %.4f (平均命中 %.2f) | 模型(symdrop30) %.4f (平均命中 %.2f) | 全局高频 %.4f' % (
        fk, hk.mean(), fm, hm.mean(), fg))
    print('配对差 知识-模型 = %+.4f, 标准误 %.4f, t = %.2f' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))))
    print('两者命中重合: 平均共同命中 %.2f | 仅知识 %.2f | 仅模型 %.2f | 并集上限 %.2f' % (
        np.minimum(hk, hm).mean(), np.maximum(hk - hm, 0).mean(), np.maximum(hm - hk, 0).mean(), np.maximum(hk, hm).mean()))
    # 知识作为辅助信号: S = z(模型) + lam * K (K为0/1指示), 用样本内最优lam估计混合的上限(偏乐观)
    Z = S[rows].astype(np.float32)
    Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-6)
    Kc = (K > 0).astype(np.float32)
    base = fm
    line = '   混合 z(模型)+lam*K: '
    for lam in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        line += ' lam=%.2f %+.4f' % (lam, (2 * top(Z + lam * Kc) / g).mean() - base)
    print(line)
