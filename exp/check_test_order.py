"""核查: 测试ID顺序是否保留原始序列的相对顺序。

症状/药ID严格按训练序列首次出现的顺序分配(已验证单调比例=1.000), 因此一个记录在原始序列中的
位置越靠后, 它能包含的症状ID就越大。若测试ID保留原始相对顺序, 则测试ID越大的记录,
其"症状最早训练出现位置"应越高; 若测试ID是随机打乱的, 则不应有趋势。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

from data import load_data

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
tr, te = sorted(labels), sorted(test)
n = len(tr)
first_sym, freq_sym = {}, {}
for i, u in enumerate(tr):
    for s in features[u]:
        first_sym.setdefault(s, i)
        freq_sym[s] = freq_sym.get(s, 0) + 1
k = np.arange(len(te))
m = np.array([min(first_sym.get(s, n + s) for s in test[u]) for u in te])
mx = np.array([max(test[u]) for u in te])
multi = np.array([len(test[u]) >= 2 for u in te])
rare = np.array([any(freq_sym.get(s, 0) <= 19 for s in test[u]) for u in te])
print('测试记录按ID十分位(若保留原始相对顺序, 应有上升趋势):')
for d in range(10):
    sel = (k >= d * len(te) // 10) & (k < (d + 1) * len(te) // 10)
    print('   十分位%d: 症状最早训练出现位置中位数 %5d | 均匀抽样理论位置 %5d | max症状ID中位数 %3d | 多症状 %.3f | 罕见症状 %.3f' % (
        d, np.median(m[sel]), 4 * (d + 0.5) * len(te) / 10, np.median(mx[sel]), multi[sel].mean(), rare[sel].mean()))
print('corr(ID顺序, 症状最早出现位置) = %.4f | corr(ID顺序, max症状ID) = %.4f | corr(ID顺序, 多症状) = %.4f | corr(ID顺序, 罕见症状) = %.4f' % (
    np.corrcoef(k, m)[0, 1], np.corrcoef(k, mx)[0, 1], np.corrcoef(k, multi)[0, 1], np.corrcoef(k, rare)[0, 1]))
