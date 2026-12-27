"""实验16: 在80%/75%两套后缀缓存上评估候选参数组, 选平均最优定稿。"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from framework import f1_topk, hits_from_top, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()

def load_split(tag):
    z = np.load(CACHE / f'retr_{tag}.npz')
    L, nv = z['L_log'], z['n_vec']
    models = {m: np.load(CACHE / f'{m}_{tag}.npy') for m in ['mlp', 'symdrop15', 'symdrop30']}
    bands = [(nv == 0, 'fallback'), (nv == 1, 'n=1'),
             ((nv >= 2) & (nv <= 3), 'n=2-3'), (nv >= 4, 'n>=4')]
    # truth
    all_train = sorted(labels)
    cut = {'suffix': 0.8, 'suffix75': 0.75}[tag]
    val_ids = all_train[int(len(all_train) * cut):]
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    return L, nv, models, bands, Y

SPLITS = {tag: load_split(tag) for tag in ['suffix', 'suffix75']}

def eval_spec(spec):
    f1s = {}
    for tag, (L, nv, models, bands, Y) in SPLITS.items():
        KM = {'K50_p2.0_idf1': np.log1p(np.maximum(np.load(CACHE / f'retr_{tag}.npz')['K50p2'], 0)),
              'K50_p3.0_idf1': np.log1p(np.maximum(np.load(CACHE / f'retr_{tag}.npz')['K50p3'], 0)),
              'K100_p2.0_idf1': np.log1p(np.maximum(np.load(CACHE / f'retr_{tag}.npz')['K100p2'], 0))}
        S = np.zeros_like(L)
        for (sel, _n), (mk, wl, tau, wk, kk) in zip(bands, spec):
            a = (nv / (nv + tau)) * wl
            S[sel] = models[mk][sel] + (a[sel])[:, None] * L[sel] + wk * KM[kk][sel]
        f1s[tag] = hits_from_top(f1_topk(S), Y)
    return f1s

CANDS = {
    'exp9(重计数)': [('symdrop30', 4, 0.05, 0.5, 'K50_p3.0_idf1'),
                   ('symdrop30', 16, 0.05, 1.5, 'K100_p2.0_idf1'),
                   ('symdrop15', 8, 2.0, 0.5, 'K100_p2.0_idf1'),
                   ('mlp', 4, 2.0, 0.75, 'K50_p2.0_idf1')],
    'suff80': [('mlp', 1, 0.05, 1.0, 'K50_p3.0_idf1'),
               ('mlp', 4, 0.5, 1.5, 'K50_p3.0_idf1'),
               ('symdrop15', 1, 5.0, 1.0, 'K50_p2.0_idf1'),
               ('symdrop30', 1, 0.05, 0.0, 'K50_p2.0_idf1')],
    'suff75': [('mlp', 1, 0.05, 1.5, 'K50_p3.0_idf1'),
               ('mlp', 1, 0.5, 1.5, 'K50_p3.0_idf1'),
               ('symdrop30', 2, 5.0, 1.0, 'K50_p2.0_idf1'),
               ('symdrop30', 1, 5.0, 1.0, 'K100_p2.0_idf1')],
    'consensus': [('mlp', 1, 0.05, 1.25, 'K50_p3.0_idf1'),
                  ('mlp', 2, 0.5, 1.5, 'K50_p3.0_idf1'),
                  ('symdrop30', 1.5, 5.0, 1.0, 'K50_p2.0_idf1'),
                  ('symdrop30', 1, 2.0, 0.5, 'K100_p2.0_idf1')],
}
best, best_avg = None, 0
for name, spec in CANDS.items():
    f1s = eval_spec(spec)
    avg = sum(f1s.values()) / len(f1s)
    print('%-14s 80%%切分=%.5f  75%%切分=%.5f  平均=%.5f' % (name, f1s['suffix'], f1s['suffix75'], avg))
    if avg > best_avg:
        best, best_avg = spec, avg
print()
print('定稿:', json.dumps(best, ensure_ascii=False))
json.dump({'bands': [{'model': c[0], 'wl': float(c[1]), 'tau': float(c[2]),
                      'wk': float(c[3]), 'knn': c[4]} for c in best]},
          open(Path(__file__).resolve().parent / 'params_final.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
