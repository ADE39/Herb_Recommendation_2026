"""研究报告用: 薄数据症状(训练集出现<=60 / <=19 次)覆盖的训练/测试记录比例。只用测试输入。
用法: .venv/Scripts/python.exe -X utf8 report/thin_check.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')
from data import load_data

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
tr, te = sorted(labels), sorted(test)
df = Counter(s for u in tr for s in features[u])
for thr in (60, 19):
    thin = {s for s, c in df.items() if c <= thr}
    a = np.mean([any(s in thin for s in features[u]) for u in tr])
    b = np.mean([any(s in thin for s in test[u]) for u in te])
    print('训练集出现<=%d 次的症状 %d 个 | 覆盖训练记录 %.1f%% | 覆盖测试记录 %.1f%%' % (thr, len(thin), 100 * a, 100 * b))
