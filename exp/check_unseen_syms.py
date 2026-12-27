"""诊断: 16 个测试独有症状(ID 374-389)涉及多少测试记录; 其输入列在训练中从未激活(权重停留在随机初始化)。
用法: python exp/check_unseen_syms.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')
from data import load_data

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
unseen = [s for s in range(374, 390)]
cnt = {s: 0 for s in unseen}
rows = 0
for u in sorted(test):
    hit = [s for s in features[u] if s in cnt]
    if hit:
        rows += 1
        for s in hit:
            cnt[s] += 1
print('测试独有症状涉及的测试记录: %d / %d (%.1f%%)' % (rows, len(test), 100 * rows / len(test)))
for s in unseen:
    print('  %3d %-8s 测试记录 %d' % (s, symptoms[s], cnt[s]))
# 训练集中这些列确实全为0
act = sum(any(s >= 374 for s in features[u]) for u in labels)
print('训练记录中含 ID>=374 症状的条数: %d' % act)
