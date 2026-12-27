"""汇总 exp33 扫描结果 + 在新方子协议下评估模型集成。

用法: python exp/sweep_summary.py [--split A]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import f1_topk, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
ap = argparse.ArgumentParser()
ap.add_argument('--split', default='A')
args = ap.parse_args()
sp = args.split

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
if sp == 'A':
    _, val_ids = split_train(labels, ratio=0.1, seed=2026)
    mx = np.load(CACHE / 'novel_mx_seed2026.npy')
else:
    val_ids = all_train[int(len(all_train) * 0.8):]
    mx = np.load(CACHE / 'novel_mx_suffix.npy')
novel = mx < 0.5 - 1e-9
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
Yn, gn = Y[novel], Y[novel].sum(1)


def f1n(S):
    return (2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn)).mean()


rows = []
for f in sorted(CACHE.glob(f'sweep{sp}_*.json')):
    d = json.load(open(f, encoding='utf-8'))
    if d.get('split', 'A') != sp:
        continue
    rows.append((f.stem.replace(f'sweep{sp}_', ''), d['novel_f1'], d['all_f1']))
base = dict((n, v) for n, v, _ in rows).get('base')
rows.sort(key=lambda x: -x[1])
print('划分%s 新方子验证 %d 条 | 各配置(基准base=%.5f):' % (sp, novel.sum(), base or 0))
for n, v, a in rows:
    mark = '' if n == 'base' or base is None else ('  <<' if v - base > 0.002 else ('  <' if v - base > 0.0005 else ''))
    print('  %-10s 新方子 %.5f (%+.5f)  全验证 %.5f%s' % (n, v, (v - base) if base else 0, a, mark))

# 集成: 同一划分内各配置的分数平均
S = {n: np.load(CACHE / f'sweep{sp}_{n}.npy').astype(np.float32) for n, _, _ in rows}
for n in S:                      # 逐模型标准化, 使不同配置的logit尺度可比
    S[n] = (S[n] - S[n].mean(1, keepdims=True)) / (S[n].std(1, keepdims=True) + 1e-6)
print()
print('集成评估(逐模型z-score后平均):')
top = [n for n, _, _ in rows if n != 'base'][:6]
for k in [2, 3, 4, 6]:
    if len(top) >= k:
        names = list(itertools.combinations(top, k)) if k <= 3 else [tuple(top[:k])]
        best = max(((f1n(sum(S[n] for n in c) / len(c)), c) for c in names), key=lambda x: x[0])
        print('  最优%d模型集成: %.5f (%+.5f)  %s' % (k, best[0], best[0] - base, ', '.join(best[1])), flush=True)
allm = [n for n, _, _ in rows]
print('  全部%d个模型平均: %.5f (%+.5f)' % (len(allm), f1n(sum(S[n] for n in allm) / len(allm)),
                                        f1n(sum(S[n] for n in allm) / len(allm)) - base))
