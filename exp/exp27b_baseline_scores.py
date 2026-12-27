"""基线双塔在后缀80划分上的逐条验证分数 (供协议检验), 严格复刻baseline.py默认配置。"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import load_data, load_name_vectors, make_labels, pad_symptoms
from framework import f1_topk, hits_from_top

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
all_train = sorted(labels)
cut = int(len(all_train) * 0.8)
train_ids, val_ids = all_train[:cut], all_train[cut:]
symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms,
                                  'symptom_ids', 'symptom_names')
herb_names = load_name_vectors(ROOT / 'features' / 'herb_bge.npz', herbs,
                               'item_ids', 'herb_names')
torch.manual_seed(2026)
np.random.seed(2026)
torch.use_deterministic_algorithms(True)
from model import HerbRecommender
model = HerbRecommender(symptom_names, herb_names, 32)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.BCEWithLogitsLoss()
rng = np.random.default_rng(2026)
x_train = pad_symptoms(features, train_ids, 'cpu')
t0 = time.time()
for epoch in range(1, 51):
    model.train()
    indices = rng.permutation(len(train_ids))
    for s in range(0, len(indices), 256):
        batch = indices[s:s + 256]
        uids = [train_ids[int(i)] for i in batch]
        loss = loss_fn(model(x_train[torch.as_tensor(batch)]),
                       make_labels(uids, labels, len(herbs), 'cpu'))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
model.eval()
S = np.zeros((len(val_ids), len(herbs)), dtype=np.float32)
with torch.no_grad():
    for s in range(0, len(val_ids), 4096):
        chunk = val_ids[s:s + 4096]
        S[s:s + len(chunk)] = model(pad_symptoms(features, chunk, 'cpu')).numpy()
np.save(CACHE / 'baseline_suffix.npy', S)
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
print('基线双塔后缀80: 总体F1=%.5f (%.0fs), 已保存逐条分数' % (
    hits_from_top(f1_topk(S), Y), time.time() - t0), flush=True)
