"""实验42: 把"固定轮次下更优的模型/模型平均"放回线上的分段混合公式里, 在新方子协议下评估。

背景: 生产环境(solution.py)固定60轮、不早停, 对应扫描里的 base(新方子0.1877);
线上提交 = base/sd0 两个模型 + 分段查表/kNN, 协议分 0.189-0.191。
固定轮次下 mh_only/wide/sd50/t09 及"28模型平均"都比base高0.002-0.003。
本实验检验: 用它们替换混合公式里的模型分量, 能否把协议分推到 0.192+。
模型分数使用原始logit平均(保持与查表项可比的尺度)。划分A(随机10%)。
用法: python exp/exp42_ensemble_blend.py [--split A|B]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import f1_topk, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
ap = argparse.ArgumentParser()
ap.add_argument('--split', default='A', choices=['A', 'B'])
args = ap.parse_args()
sp = args.split
features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
all_train = sorted(labels)
if sp == 'A':
    _, val_ids = split_train(labels, ratio=0.1, seed=2026)
    novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
    z = np.load(CACHE / 'retr_seed2026_0.1.npz')
    L, nv = z['L_log'].astype(np.float32), z['n_vec']
    # 该缓存与 test_signals.npz 一样, 存的已是 log1p(max(投票,0)), 直接使用(与 solution.run 一致)
    KM = {(K, p): np.load(CACHE / f'knn_K{K}_p{p}_idf1_seed2026.npy').astype(np.float32)
          for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
else:
    val_ids = all_train[int(len(all_train) * 0.8):]
    novel = np.load(CACHE / 'novel_mx_suffix.npy') < 0.5 - 1e-9
    z = np.load(CACHE / 'retr_suffix.npz')
    L, nv = z['L_log'].astype(np.float32), z['n_vec']
    KM = {(50, 3.0): np.log1p(np.maximum(z['K50p3'], 0)).astype(np.float32),
          (50, 2.0): np.log1p(np.maximum(z['K50p2'], 0)).astype(np.float32),
          (100, 2.0): np.log1p(np.maximum(z['K100p2'], 0)).astype(np.float32)}
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
Yn, gn = Y[novel], Y[novel].sum(1)
bands = np.zeros(len(val_ids), dtype=np.int64)
bands[nv == 1] = 1
bands[(nv >= 2) & (nv <= 3)] = 2
bands[nv >= 4] = 3
BANDS = [  # 与 solution.py 一致: (wl, tau, wk, K, power)
    dict(wl=1.0, tau=0.05, wk=1.5, K=50, power=3.0),
    dict(wl=1.0, tau=0.5, wk=1.5, K=50, power=3.0),
    dict(wl=2.0, tau=5.0, wk=1.0, K=50, power=2.0),
    dict(wl=1.0, tau=5.0, wk=1.0, K=100, power=2.0),
]


def f1n(S):
    return (2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn)).mean()


names = sorted(p.stem[len(f'sweep{sp}_'):] for p in CACHE.glob(f'sweep{sp}_*.npy'))
S = {n: np.load(CACHE / f'sweep{sp}_{n}.npy').astype(np.float32) for n in names}
TOP = [n for n in ['mh_only', 'wide', 'sd50', 't09', 'drop5', 'bot128'] if n in S]
MLP_GROUP = [n for n in names if not n.startswith('tower') and n not in ('softmax', 'bge_only', 'bot8', 'bot16', 'bn')]
def zavg(ns):
    """逐行z-score后平均, 再还原到base的logit尺度(保持与查表项的相对权重)。"""
    Z = sum((S[n] - S[n].mean(1, keepdims=True)) / (S[n].std(1, keepdims=True) + 1e-6) for n in ns) / len(ns)
    return Z * S['base'].std(1, keepdims=True).mean()


CUR = [n for n in ['mh_only', 'wide', 'sd50', 't09', 'drop5', 'bot128', 'ep120', 'lr3e-4', 'base', 'wd1e-3', 'sd0', 'bot64'] if n in S]
COMP = {
    'base(纯)': lambda: S['base'],
    'mh_only(纯)': lambda: S['mh_only'],
    'MLP族%d个 原始平均' % len(MLP_GROUP): lambda: sum(S[n] for n in MLP_GROUP) / len(MLP_GROUP),
    'MLP族%d个 z平均' % len(MLP_GROUP): lambda: zavg(MLP_GROUP),
    '精选%d个 z平均' % len(CUR): lambda: zavg(CUR),
    '精选%d个 原始平均' % len(CUR): lambda: sum(S[n] for n in CUR) / len(CUR),
}


def blend(mk_fn, band_model=None):
    """按 solution.py 的分段公式融合; band_model(b) 给出第b段使用的模型分量(默认同一分量)。"""
    M = None if band_model is not None else mk_fn()
    out = np.zeros_like(L)
    for b, cfg in enumerate(BANDS):
        sel = bands == b
        comp = M if band_model is None else band_model(b)
        a = nv[sel] / (nv[sel] + cfg['tau']) * cfg['wl']
        out[sel] = comp[sel] + a[:, None] * L[sel] + cfg['wk'] * KM[(cfg['K'], cfg['power'])][sel]
    return out


print('划分%s 新方子 %d 条 | 分段公式与线上一致 (wl,tau,wk,K,power)=%s' % (sp, novel.sum(), [(c['wl'], c['tau'], c['wk'], c['K'], c['power']) for c in BANDS]))
print('固定轮次配置(纯模型)新方子F1: ' + '  '.join('%s %.5f' % (n, f1n(S[n])) for n in ['base', 'sd0', 'mh_only', 'wide', 'sd50'] + TOP[3:] if n in S))
print()
print('%-26s %10s %12s' % ('模型分量', '纯模型', '+分段查表/kNN'))
light = lambda b: S['sd0'] if b <= 1 else S['base']          # 线上: 前2段用mlp(symdrop=0), 后2段用symdrop30
print('%-26s %10s %12.5f   <- 线上配置(固定轮次模型)' % ('线上: sd0/base 分段', '—', f1n(blend(None, light))))
for name, fn in COMP.items():
    print('%-26s %10.5f %12.5f   (融合-纯=%+.5f)' % (name, f1n(fn()), f1n(blend(fn)), f1n(blend(fn)) - f1n(fn())))
print()
print('平均分量的模型再叠检索权重缩放(检验检索项相对权重是否仍合适):')
for name in [k for k in COMP if 'z平均' in k or '原始平均' in k]:
    M = COMP[name]()
    line = '   %-24s' % name
    for scale in [0.75, 1.0, 1.5]:
        line += '  检索x%.2f: %.5f' % (scale, f1n(blend(lambda: M) if scale == 1.0 else
                                                  blend(lambda: M / scale)))     # 模型整体缩小等价于检索项放大
    print(line)
