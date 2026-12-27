"""校准实验: 在与最终方案完全相同的本地验证协议下训练并评估官方基线双塔。

README给出基线在平台测试集的实测F1@5=0.17427。若基线本地分≈0.174,
则"本地验证分≈平台分"的换算成立, 最终方案的平台预期(本地0.2548)可信。
严格复刻baseline.py默认配置: dim=32, lr=1e-3, batch=256, 50轮, seed=2026。
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

from data import (load_data, load_name_vectors, make_labels, pad_symptoms,
                  split_train)
from metrics import f1_at_5
from model import HerbRecommender

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)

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
print(f'基线双塔: train={len(train_ids)}, val={len(val_ids)}', flush=True)
t0 = time.time()
for epoch in range(1, 51):
    model.train()
    indices = rng.permutation(len(train_ids))
    loss_sum = 0.0
    for start in range(0, len(indices), 256):
        batch = indices[start:start + 256]
        user_ids = [train_ids[int(i)] for i in batch]
        logits = model(x_train[torch.as_tensor(batch)])
        target = make_labels(user_ids, labels, len(herbs), 'cpu')
        loss = loss_fn(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(batch)
    if epoch % 10 == 0:
        print(f'ep{epoch} loss={loss_sum / len(train_ids):.6f} ({time.time()-t0:.0f}s)', flush=True)

# 预测验证集
model.eval()
S = np.zeros((len(val_ids), len(herbs)), dtype=np.float32)
with torch.no_grad():
    for s in range(0, len(val_ids), 4096):
        chunk = val_ids[s:s + 4096]
        S[s:s + len(chunk)] = model(pad_symptoms(features, chunk, 'cpu')).numpy()
ranked = np.argsort(-S, axis=1, kind='stable')[:, :5]
preds = {u: row.tolist() for u, row in zip(val_ids, ranked)}
truth = {u: sorted(labels[u]) for u in val_ids}
f1 = f1_at_5(preds, truth)
print(f'基线双塔 本地验证 F1@5 = {f1:.5f}  (平台实测: 0.17427)', flush=True)
print(f'校准比率 本地/平台 = {f1/0.17427:.4f}', flush=True)
