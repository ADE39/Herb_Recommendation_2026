"""实验11: 同义词感知的软合并计数 (语义相似组借入处方计数)。

sim(S_u, S_g) = mean/max_{s in S_u} max_{t in S_g} cosBGE(s,t)   (组级语义相似度)
C_soft(u) = Σ_{g in topG, g≠exact} sim^alpha * (n_g/(n_g+c)) * counts_g
融合: S = model + a(n)*wl*log1p(C_exact) + ws*log1p(C_soft) + wk*K
仅在 n<=3 与回退段开启 ws, 其余段保持 exp9 参数。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from framework import f1_topk, hits_from_top, load_all, make_split
from collections import Counter, defaultdict

CACHE = Path(__file__).resolve().parent / 'cache'
SEED, RATIO = 2026, 0.1

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
tr_ids, va_ids = make_split(labels, seed=SEED, ratio=RATIO)
va_truth = np.zeros((len(va_ids), 805), dtype=np.float32)
for r, u in enumerate(va_ids):
    va_truth[r, list(labels[u])] = 1.0

models = {
    'mlp': np.load(CACHE / f'Sva_seed{SEED}_ep80.npy'),
    'symdrop15': np.load(CACHE / 'mlp_symdrop0.15_val.npy'),
    'symdrop30': np.load(CACHE / 'mlp_symdrop0.3_val.npy'),
}
z = np.load(CACHE / f'retr_seed{SEED}_{RATIO}.npz')
L_log, n_vec = z['L_log'], z['n_vec']
Kmats = {k: np.load(CACHE / f'knn_{k}_seed{SEED}.npy')
         for k in ['K50_p2.0_idf1', 'K50_p3.0_idf1', 'K100_p2.0_idf1']}

# ---------- 组表 ----------
t0 = time.time()
def key_of(fset): return tuple(sorted(fset))
group_syms, group_cnt, group_n = {}, {}, {}
for u in tr_ids:
    k = key_of(features[u])
    if k not in group_cnt:
        group_cnt[k] = np.zeros(805)
        group_syms[k] = list(k)
        group_n[k] = 0
    group_cnt[k][list(labels[u])] += 1
    group_n[k] += 1
gkeys = list(group_cnt)
print('组数: %d (%.0fs)' % (len(gkeys), time.time() - t0))

C = np.stack([group_cnt[k] for k in gkeys])          # [G,805]
Ng = np.array([group_n[k] for k in gkeys], dtype=np.float32)
G_MAT = np.zeros((len(gkeys), 390), dtype=np.float32)
for gi, k in enumerate(gkeys):
    G_MAT[gi, list(k)] = 1.0

# A[g, s] = 组g的症状与症状s的最大BGE余弦
CB = sym_bge / np.linalg.norm(sym_bge, axis=1, keepdims=True)
t0 = time.time()
A = np.full((len(gkeys), 390), -1.0, dtype=np.float32)
for gi in range(len(gkeys)):
    ts = np.nonzero(G_MAT[gi])[0]
    A[gi] = (CB[ts] @ CB.T).max(axis=0)
print('语义矩阵 A: %.0fs' % (time.time() - t0))

# ---------- 每条val记录的topG候选 ----------
TOPG = 30
t0 = time.time()
cand_ids = np.zeros((len(va_ids), TOPG), dtype=np.int64)
cand_sim = np.zeros((len(va_ids), TOPG), dtype=np.float32)
for r, u in enumerate(va_ids):
    S_u = features[u]
    k_exact = key_of(S_u)
    sim_max = A[:, S_u].max(axis=1)
    sim_cov = A[:, S_u].mean(axis=1)
    for gi, k in enumerate(gkeys):
        if k == k_exact:
            sim_max[gi] = -1
            sim_cov[gi] = -1
    top = np.argsort(-sim_max, kind='stable')[:TOPG]
    cand_ids[r] = top
    cand_sim[r] = sim_max[top]
print('候选构建: %.0fs' % (time.time() - t0))

def soft_counts(agg, alpha, c):
    out = np.zeros((len(va_ids), 805), dtype=np.float32)
    for r in range(len(va_ids)):
        s = cand_sim[r] if agg == 'max' else None
        if agg == 'cov':
            S_u = features[va_ids[r]]
            s = A[cand_ids[r]][:, S_u].mean(axis=1)
        w = np.power(np.maximum(s, 0), alpha) * (Ng[cand_ids[r]] / (Ng[cand_ids[r]] + c))
        out[r] = w @ C[cand_ids[r]]
    return out

def f1_band(S, sel):
    return hits_from_top(f1_topk(S[sel]), va_truth[sel])

bands = [(n_vec == 0, 'fallback'), (n_vec == 1, 'n=1'),
         ((n_vec >= 2) & (n_vec <= 3), 'n=2-3'), (n_vec >= 4, 'n>=4')]
BAND_CFG = [  # exp9 参数 (model, wl, tau, wk, knn_key)
    ('symdrop30', 4.0, 0.05, 0.5, 'K50_p3.0_idf1'),
    ('symdrop30', 16.0, 0.05, 1.5, 'K100_p2.0_idf1'),
    ('symdrop15', 8.0, 2.0, 0.5, 'K100_p2.0_idf1'),
    ('mlp', 4.0, 2.0, 0.75, 'K50_p2.0_idf1'),
]

def build_S(cfgs, soft_ws, C_soft):
    S = np.zeros_like(L_log)
    for bi, ((sel, _n), (mk, wl, tau, wk, kk)) in enumerate(zip(bands, cfgs)):
        a = (n_vec / (n_vec + tau)) * wl
        soft = ws * np.log1p(C_soft[sel]) if (soft_ws[bi] and C_soft is not None) else 0
        S[sel] = (models[mk][sel] + (a[sel])[:, None] * L_log[sel]
                  + wk * Kmats[kk][sel] + soft)
    return S

base_S = build_S(BAND_CFG, [0, 0, 0, 0], None)
f0 = hits_from_top(f1_topk(base_S), va_truth)
print('基线(分段最优): F1=%.5f' % f0)
for sel, nm in bands:
    print('  %s: %.5f (n=%d)' % (nm, f1_band(base_S, sel), sel.sum()))

# 纯软计数信号诊断
C_soft0 = soft_counts('max', 3, 5)
sel_fb = bands[0][0]
print('纯软计数(log1p)在回退段: %.5f' % f1_band(np.log1p(C_soft0), sel_fb))
print('纯kNN在回退段: %.5f' % f1_band(Kmats['K50_p3.0_idf1'], sel_fb))

# ---------- 网格: 每段独立搜 ws × (agg, alpha, c) ----------
results = {}
for bi in [0, 1, 2]:
    sel, nm = bands[bi]
    best_b = (0, None)
    for agg in ['max', 'cov']:
        for alpha in [2, 3, 4]:
            for c in [3, 10]:
                C_soft = soft_counts(agg, alpha, c)
                for ws in [0.25, 0.5, 1.0, 2.0, 4.0]:
                    soft_ws = [0, 0, 0, 0]
                    soft_ws[bi] = ws
                    f1 = hits_from_top(f1_topk(build_S(BAND_CFG, soft_ws, C_soft)), va_truth)
                    if f1 > best_b[0]:
                        best_b = (f1, (agg, alpha, c, ws))
    results[nm] = best_b
    print(f'{nm}: agg={best_b[1][0]}, alpha={best_b[1][1]}, c={best_b[1][2]}, ws={best_b[1][3]} -> {best_b[0]:.5f}', flush=True)

# 组合最优配置
C_softs = {nm: soft_counts(*cfg[:3]) for nm, cfg in [(k, v[1]) for k, v in results.items()]}
soft_ws = [0, 0, 0, 0]
for bi, (sel, nm) in enumerate(bands[:3]):
    soft_ws[bi] = results[nm][1][3]
S_final = np.zeros_like(L_log)
for bi, ((sel, nm), (mk, wl, tau, wk, kk)) in enumerate(zip(bands, BAND_CFG)):
    a = (n_vec / (n_vec + tau)) * wl
    ws = soft_ws[bi]
    CS = C_softs.get(nm)
    add = ws * np.log1p(CS[sel]) if ws and CS is not None else 0
    S_final[sel] = models[mk][sel] + (a[sel])[:, None] * L_log[sel] + wk * Kmats[kk][sel] + add
f_final = hits_from_top(f1_topk(S_final), va_truth)
print('软合并组合后: F1=%.5f (基线 %.5f, 提升 %+.5f)' % (f_final, f0, f_final - f0))
for sel, nm in bands:
    print('  %s: %.5f' % (nm, f1_band(S_final, sel)))
