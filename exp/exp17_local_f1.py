"""实验17: 从solution.py读取最终BANDS参数, 在两个后缀切分上计算本地F1@5。

这就是最终提交配置的本地估计分; 真实测试集F1只能由平台计算。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

import solution
from framework import f1_topk, hits_from_top, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
BANDS = solution.BANDS
print('solution.py 最终参数:')
for b, cfg in zip(['n=0回退', 'n=1', 'n=2-3', 'n>=4'], BANDS):
    print('  %-6s model=%-9s wl=%g tau=%g wk=%g K=%d p=%g' % (
        b, cfg['model'], cfg['wl'], cfg['tau'], cfg['wk'], cfg['K'], cfg['power']))

def load_split(tag, frac):
    all_train = sorted(labels)
    cut = int(len(all_train) * frac)
    val_ids = all_train[cut:]
    z = np.load(CACHE / f'retr_{tag}.npz')
    L, nv = z['L_log'], z['n_vec']
    KM = {k: np.log1p(np.maximum(z[k], 0)) for k in ['K50p2', 'K50p3', 'K100p2']}
    models = {m: np.load(CACHE / f'{m}_{tag}.npy') for m in ['mlp', 'symdrop15', 'symdrop30']}
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    bands = [(nv == 0, 'n=0'), (nv == 1, 'n=1'),
             ((nv >= 2) & (nv <= 3), 'n=2-3'), (nv >= 4, 'n>=4')]
    return L, nv, models, KM, bands, Y

kmap = {50: 'K50p2', 100: 'K100p2'}
f1s = {}
for tag, frac in [('suffix', 0.8), ('suffix75', 0.75)]:
    L, nv, models, KM, bands, Y = load_split(tag, frac)
    S = np.zeros_like(L)
    print(f'\n{tag} (训练{int(len(sorted(labels))*frac)}条, 验证{Y.shape[0]}条):')
    for (sel, nm), cfg in zip(bands, BANDS):
        a = (nv / (nv + cfg['tau'])) * cfg['wl']
        kk = kmap[cfg['K']] if cfg['power'] == 2.0 else 'K50p3'
        S[sel] = (models[cfg['model']][sel] + (a[sel])[:, None] * L[sel]
                  + cfg['wk'] * KM[kk][sel])
        fb = hits_from_top(f1_topk(S[sel]), Y[sel])
        print('  %-6s F1@5=%.5f (n=%d)' % (nm, fb, sel.sum()))
    f1 = hits_from_top(f1_topk(S), Y)
    f1s[tag] = f1
    print('  总体 F1@5 = %.5f' % f1)

print('\n最终配置本地估计: 80%%切分=%.5f, 75%%切分=%.5f, 平均=%.5f' % (
    f1s['suffix'], f1s['suffix75'], sum(f1s.values()) / 2))
