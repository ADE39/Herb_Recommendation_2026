"""研究报告用: 重新计算报告中引用的数据统计量, 写入 report/stats.json。

只使用比赛提供的训练集与测试集的输入(症状), 不涉及任何测试标签。
用法: .venv/Scripts/python.exe -X utf8 report/report_stats.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp'))
sys.stdout.reconfigure(encoding='utf-8')
from data import load_data, split_train
from novelkit import novel_max_jaccard, unique_mask

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
tr, te = sorted(labels), sorted(test)
out = {'n_train': len(tr), 'n_test': len(te), 'n_herbs': len(herbs), 'n_syms': len(symptoms)}
out['n_inter'] = sum(len(labels[u]) for u in tr)
g = np.array([len(labels[u]) for u in tr])
out['herbs_per_rec'] = [round(float(g.mean()), 2), int(np.median(g)), int(g.min()), int(g.max())]


def symstats(ids, src):
    c = np.array([len(src[u]) for u in ids])
    return {'mean': round(float(c.mean()), 2), 'one': round(float((c == 1).mean()), 4),
            'two': round(float((c == 2).mean()), 4), 'three': round(float((c >= 3).mean()), 4), 'max': int(c.max())}


out['sym_train'], out['sym_test'] = symstats(tr, features), symstats(te, test)

# 症状组合
combo_tr = Counter(tuple(sorted(features[u])) for u in tr)
out['n_combo_train'] = len(combo_tr)
nv = np.array([combo_tr.get(tuple(sorted(test[u])), 0) for u in te])
out['test_combo_seen'] = round(float((nv > 0).mean()), 4)
out['test_bands'] = {'n0': round(float((nv == 0).mean()), 4), 'n1': round(float((nv == 1).mean()), 4),
                     'n23': round(float(((nv >= 2) & (nv <= 3)).mean()), 4), 'n4': round(float((nv >= 4).mean()), 4)}
out['n_combo_test'] = len(set(tuple(sorted(test[u])) for u in te))
chief_tr = set(features[u][0] for u in tr)
out['test_chief_unseen'] = int(sum(test[u][0] not in chief_tr for u in te))

# 药味频率
freq = Counter(h for u in tr for h in labels[u])
out['n_herbs_train'] = len(freq)
out['test_only_herbs'] = len(herbs) - len(freq)
out['top_herbs'] = [(herbs[h], c, round(c / len(tr), 4)) for h, c in freq.most_common(8)]
out['herbs_freq_le2'] = int(sum(c <= 2 for c in freq.values()))
out['herbs_freq_le10'] = int(sum(c <= 10 for c in freq.values()))

# 不同处方数 / 无近重复记录
out['n_distinct_rx'] = len(set(frozenset(labels[u]) for u in tr))
uniq = unique_mask(features, labels, tr)
out['n_unique_recs'] = int(uniq.sum())

# 训练序列相邻记录 vs 随机记录对的处方 Jaccard
n = len(tr)
Y = np.zeros((n, 805), dtype=np.float32)
for r, u in enumerate(tr):
    Y[r, list(labels[u])] = 1.0
gs = Y.sum(1)


def jac(i, j):
    inter = (Y[i] * Y[j]).sum(1)
    return inter / (gs[i] + gs[j] - inter)


rng = np.random.default_rng(0)
rand = jac(rng.permutation(n), rng.permutation(n))
adj = jac(np.arange(n - 1), np.arange(1, n))
d5 = jac(np.arange(n - 5), np.arange(5, n))
out['jaccard'] = {'adjacent': round(float(adj.mean()), 4), 'dist5': round(float(d5.mean()), 4),
                  'random': round(float(rand.mean()), 4)}

# 新方子协议 (划分A)
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
mx = novel_max_jaccard(features, labels, train_ids, val_ids)
novel = mx < 0.5 - 1e-9
ns = np.array([len(features[u]) for u in val_ids])[novel]
gn = np.array([len(labels[u]) for u in val_ids])[novel]
thin = np.array([freq_s := Counter(s for u in train_ids for s in features[u]).get(test and 0, 0)])  # placeholder
df = Counter(s for u in train_ids for s in features[u])
thin_ids = {s for s, c in df.items() if c <= 60}
is_thin = np.array([any(s in thin_ids for s in features[u]) for u in val_ids])
out['novel'] = {'n_val': len(val_ids), 'n_novel': int(novel.sum()), 'multi': round(float((ns >= 2).mean()), 4),
                'herbs_mean': round(float(gn.mean()), 2), 'thin': round(float(is_thin[novel].mean()), 4)}
out['val_thin'] = round(float(is_thin.mean()), 4)
is_thin_tr = np.array([any(s in thin_ids for s in features[u]) for u in train_ids])
out['train_thin'] = round(float(is_thin_tr.mean()), 4)
is_thin_te = np.array([any(s in thin_ids for s in test[u]) for u in te])
out['test_thin'] = round(float(is_thin_te.mean()), 4)

# 症状频率分布
cs = Counter(s for u in tr for s in features[u])
out['syms_le60'] = int(sum(c <= 60 for c in cs.values()))
out['syms_train'] = len(cs)
(ROOT / 'report' / 'stats.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=1))
