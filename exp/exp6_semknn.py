"""实验6: 语义kNN (BGE症状质心余弦相似) 信号, 专门帮助回退记录。"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import f1_topk, hits_from_top, load_all, make_split

CACHE = Path(__file__).resolve().parent / 'cache'
SEED, RATIO = 2026, 0.1

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0
Sva = np.load(CACHE / f'Sva_seed{SEED}_ep80.npy')
z = np.load(CACHE / f'retr_seed{SEED}_{RATIO}.npz')
L_log, n_vec = z['L_log'], z['n_vec']

# 训练记录的 BGE 质心矩阵
t0 = time.time()
C_tr = np.zeros((len(tr_ids), 512), dtype=np.float32)
for r, u in enumerate(tr_ids):
    C_tr[r] = sym_bge[features[u]].mean(0)
C_tr /= (np.linalg.norm(C_tr, axis=1, keepdims=True) + 1e-9)
C_va = np.zeros((len(va_ids), 512), dtype=np.float32)
for r, u in enumerate(va_ids):
    C_va[r] = sym_bge[features[u]].mean(0)
C_va /= (np.linalg.norm(C_va, axis=1, keepdims=True) + 1e-9)
sims = C_va @ C_tr.T                     # [N_va, N_tr]
print('语义相似度: %.0fs' % (time.time() - t0))

lab_mat = np.zeros((len(tr_ids), 805), dtype=np.float32)
for r, u in enumerate(tr_ids):
    lab_mat[r, list(labels[u])] = 1.0

def semantic_knn(K, power=2.0):
    idx = np.argpartition(-sims, K - 1, axis=1)[:, :K]
    w = np.power(np.maximum(np.take_along_axis(sims, idx, 1), 0), power)
    votes = np.zeros((sims.shape[0], 805), dtype=np.float32)
    for r in range(sims.shape[0]):
        votes[r] = w[r] @ lab_mat[idx[r]]
    return np.log1p(votes)

SK = semantic_knn(50)
print('纯语义kNN: F1@5=%.5f' % hits_from_top(f1_topk(SK), va_truth))

# 与现有最优融合叠加
K_log = np.log1p(np.maximum(z['Kva'], 0))
S_base = Sva + (n_vec / (n_vec + 0.05))[:, None] * 8.0 * L_log + 0.75 * K_log
print('当前最优融合: F1@5=%.5f' % hits_from_top(f1_topk(S_base), va_truth))
for ws in [0.1, 0.25, 0.5, 0.75, 1.0]:
    f1 = hits_from_top(f1_topk(S_base + ws * SK), va_truth)
    print('融合+语义kNN(ws=%.2f): F1=%.5f' % (ws, f1))

# 回退记录专项: 语义kNN vs ID-kNN vs MLP
fb = n_vec == 0
print('回退记录数:', fb.sum())
def f1_subset(S, sel):
    t = f1_topk(S[sel])
    return hits_from_top(t, va_truth[sel])
print('回退上: 纯MLP=%.5f ID-kNN=%.5f 语义kNN=%.5f' % (
    f1_subset(Sva, fb), f1_subset(K_log, fb), f1_subset(SK, fb)))
print('回退上: MLP+IDkNN=%.5f MLP+语义kNN=%.5f 三者融合=%.5f' % (
    f1_subset(Sva + 0.75 * K_log, fb), f1_subset(Sva + 0.75 * SK, fb),
    f1_subset(Sva + 0.75 * K_log + 0.5 * SK, fb)))
