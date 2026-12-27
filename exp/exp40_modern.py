"""核查: 测试集过度代表的"现代层"症状, 其方子是否规整? 模型在上面表现如何?

测试集中心悸/胸闷/食欲不振/头晕/腹泻/疲乏等症状有50%-78%落在测试集(随机划分应为20%),
而古典症状只有约13%。定义"现代层代理": 含任一过度代表症状(z>4)的记录。
比较: (1) 该层与古典层在训练集中的方子规整度(留一预言机);
      (2) 模型(划分A/B验证, 新方子协议)在两层上的F1。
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
tr = sorted(labels)
r = len(test) / (len(test) + len(tr))
cs = np.zeros(390); ct = np.zeros(390)
for u in tr:
    cs[features[u]] += 1
for u in test:
    ct[test[u]] += 1
tot = cs + ct
z = (ct - tot * r) / np.sqrt(tot * r * (1 - r) + 1e-9)
MODERN = (z > 4) & (tot >= 100)
classic_under = (z < -4) & (tot >= 100)
print('现代层代理症状(%d个): %s' % (MODERN.sum(), ' '.join(symptoms[s] for s in np.where(MODERN)[0])))
is_mod = lambda fs: any(MODERN[s] for s in fs)
print('含现代层症状的记录占比: 训练 %.1f%% (%d条)  测试 %.1f%% (%d条)' % (
    100 * np.mean([is_mod(features[u]) for u in tr]), sum(is_mod(features[u]) for u in tr),
    100 * np.mean([is_mod(test[u]) for u in test]), sum(is_mod(test[u]) for u in test)))
print('只含古典代表不足症状的记录占比: 训练 %.1f%%  测试 %.1f%%' % (
    100 * np.mean([any(classic_under[s] for s in features[u]) for u in tr]),
    100 * np.mean([any(classic_under[s] for s in test[u]) for u in test])))

# (1) 训练集内: 现代层 vs 其余 的方子规整度(按主症留一预言机) 与 药味数
Y = np.zeros((len(tr), 805), dtype=np.float32)
for i, u in enumerate(tr):
    Y[i, list(labels[u])] = 1.0
rows_mod = np.array([i for i, u in enumerate(tr) if is_mod(features[u])])
rows_cls = np.array([i for i, u in enumerate(tr) if not is_mod(features[u])])
freq = Y.sum(0)
hf = np.zeros(805); hf[np.argsort(-freq, kind='stable')[:5]] = np.arange(5, 0, -1)


def loo(rows):
    groups = defaultdict(list)
    for i in rows:
        groups[features[tr[i]][0]].append(i)
    sc, fm = [], []
    for g in groups.values():
        if len(g) < 11:
            continue
        cnt = Y[g].sum(0)
        for i in g:
            order = np.lexsort((-freq, -(cnt - Y[i])))
            sc.append(2 * Y[i, order[:5]].sum() / (5 + Y[i].sum()))
            fm.append(2 * Y[i, hf > 0].sum() / (5 + Y[i].sum()))
    return np.mean(sc), np.mean(fm), len(sc)


for name, rows in [('现代层', rows_mod), ('其余', rows_cls)]:
    o, f, m = loo(rows)
    print('%s: %d条, 平均药味数 %.2f, 单症状占比 %.2f | 留一预言机(按主症, 组>=10) %.4f  高频Top-5 %.4f (覆盖%d条)' % (
        name, len(rows), Y[rows].sum(1).mean(), np.mean([len(features[tr[i]]) == 1 for i in rows]), o, f, m))

# (2) 模型在两层上的验证F1
print()
print('模型(symdrop30)在验证集两层上的F1:')
all_train = sorted(labels)
SPLITS = {
    'A': (split_train(labels, ratio=0.1, seed=2026)[1], 'novel_mx_seed2026.npy', 'mlp_symdrop0.3_val.npy'),
    'B': (all_train[int(len(all_train) * 0.8):], 'novel_mx_suffix.npy', 'symdrop30_suffix.npy'),
}
for sp, (val_ids, mxf, sf) in SPLITS.items():
    Yv = np.zeros((len(val_ids), 805), dtype=np.float32)
    for i, u in enumerate(val_ids):
        Yv[i, list(labels[u])] = 1.0
    novel = np.load(CACHE / mxf) < 0.5 - 1e-9
    S = np.load(CACHE / sf).astype(np.float32)
    hits = np.take_along_axis(Yv, f1_topk(S), 1).sum(1)
    f1 = 2 * hits / (5 + Yv.sum(1))
    m = np.array([is_mod(features[u]) for u in val_ids])
    for name, sel in [('现代层', m), ('其余', ~m), ('全体', np.ones(len(m), bool))]:
        for nn, nm in [('新方子', novel), ('全部验证', np.ones(len(m), bool))]:
            k = sel & nm
            print('   划分%s %-4s|%-5s %4d条  F1 %.4f  平均命中 %.2f' % (sp, name, nn, k.sum(), f1[k].mean(), hits[k].mean()))

# (3) 现代层里最常见的方子长什么样
print()
print('现代层训练记录中, 主症为心悸/胸闷/头晕/食欲不振 的方子样例:')
for tgt in ['心悸', '胸闷', '头晕', '食欲不振']:
    s = symptoms.index(tgt)
    ex = [u for u in tr if features[u][0] == s][:6]
    for u in ex:
        print('   %s | %s -> %s' % ('/'.join(symptoms[x] for x in features[u]), tgt, ' '.join(herbs[h] for h in labels[u])))
