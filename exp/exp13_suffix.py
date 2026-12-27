"""实验13/14: 后缀划分协议 (模拟真实的按块划分)。

真实测试集=全体记录的末尾20%, 且重复组0跨越边界(按块划分证据)。
本地协议: 训练区(0..27011)的前80%训练, 后20%(21609..27011)验证。

exp13: 基线双塔在该协议下的F1 (对照平台0.17427 -> 验证协议保真度)
exp14: 完整分段融合方案在该协议下的F1 (平台真实预期)
用法: python exp13_suffix.py [baseline|blend]
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

import torch
from data import load_data, load_name_vectors, make_labels, pad_symptoms
from metrics import f1_at_5
from model import HerbRecommender

CACHE = Path(__file__).resolve().parent / 'cache'
TAG = 'suffix'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'baseline'

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
all_train = sorted(labels)
CUT = int(len(all_train) * 0.8)
train_ids, val_ids = all_train[:CUT], all_train[CUT:]
print(f'后缀划分: train={len(train_ids)} (0..{train_ids[-1]}), val={len(val_ids)} ({val_ids[0]}..{val_ids[-1]})')

# 孪生统计: val记录的完整处方是否出现在train侧
from collections import defaultdict
pres_by_combo = defaultdict(set)
for u in train_ids:
    pres_by_combo[tuple(sorted(features[u]))].add(tuple(sorted(labels[u])))
n_twin, n_match = 0, 0
for u in val_ids:
    k = tuple(sorted(features[u]))
    if k in pres_by_combo:
        n_match += 1
        if tuple(sorted(labels[u])) in pres_by_combo[k]:
            n_twin += 1
print('后缀val: 组合命中率=%.3f, 处方孪生率=%.3f (随机划分协议约0.23)' % (
    n_match / len(val_ids), n_twin / len(val_ids)))

if MODE == 'baseline':
    symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(ROOT / 'features' / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.use_deterministic_algorithms(True)
    model = HerbRecommender(symptom_names, herb_names, 32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(2026)
    x_train = pad_symptoms(features, train_ids, 'cpu')
    t0 = time.time()
    for epoch in range(1, 51):
        model.train()
        indices = rng.permutation(len(train_ids))
        tot = 0.0
        for s in range(0, len(indices), 256):
            batch = indices[s:s + 256]
            uids = [train_ids[int(i)] for i in batch]
            loss = loss_fn(model(x_train[torch.as_tensor(batch)]),
                           make_labels(uids, labels, len(herbs), 'cpu'))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            tot += loss.item() * len(batch)
        if epoch % 10 == 0:
            print(f'ep{epoch} loss={tot/len(train_ids):.6f} ({time.time()-t0:.0f}s)', flush=True)
    model.eval()
    S = np.zeros((len(val_ids), len(herbs)), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(val_ids), 4096):
            chunk = val_ids[s:s + 4096]
            S[s:s + len(chunk)] = model(pad_symptoms(features, chunk, 'cpu')).numpy()
    ranked = np.argsort(-S, axis=1, kind='stable')[:, :5]
    preds = {u: row.tolist() for u, row in zip(val_ids, ranked)}
    f1 = f1_at_5(preds, {u: sorted(labels[u]) for u in val_ids})
    print(f'基线双塔 后缀协议 F1@5 = {f1:.5f}  (随机协议0.21521, 平台0.17427)', flush=True)
