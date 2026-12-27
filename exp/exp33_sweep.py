"""实验33: 新方子协议下的模型正则化/结构扫描 (划分A: 随机10%, 新方子验证1264条)。

用法: python exp/exp33_sweep.py --cfg base
每个配置独立进程, 结果写 exp/cache/sweepA_{cfg}.npy/.json。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from data import split_train
from framework import bge_mean, f1_topk, hits_from_top, load_all, multihot
from novelkit import novel_max_jaccard
import trainlib

CACHE = Path(__file__).resolve().parent / 'cache'
B = dict(hidden=(1024, 512), dropout=(0.3, 0.2), norm=None, wd=1e-5, lr=1e-3, bs=256,
         epochs=60, symdrop=0.3, loss='bce', in_mode='both', seed=12, bottleneck=None)
CONFIGS = {
    'base': {}, 'drop5': dict(dropout=(0.5, 0.4)), 'drop6': dict(dropout=(0.6, 0.5)),
    'small': dict(hidden=(512, 256), dropout=(0.4, 0.3)),
    'wide': dict(hidden=(2048, 1024), dropout=(0.5, 0.4)),
    'deep3': dict(hidden=(1024, 512, 256), dropout=(0.4, 0.3, 0.2)),
    'ln': dict(norm='ln'), 'bn': dict(norm='bn'),
    'wd1e-3': dict(wd=1e-3), 'wd1e-2': dict(wd=1e-2),
    'ep30': dict(epochs=30), 'ep120': dict(epochs=120),
    'lr3e-4': dict(lr=3e-4, epochs=120), 'lr3e-3': dict(lr=3e-3),
    'sd50': dict(symdrop=0.5), 'sd0': dict(symdrop=0.0),
    'bge_only': dict(in_mode='bge'), 'mh_only': dict(in_mode='mh'),
    'softmax': dict(loss='softmax'), 'pw20': dict(loss='pw20'), 't09': dict(loss='t09'),
    'bs1024': dict(bs=1024, lr=2e-3),
    # 低秩输出瓶颈: 模拟双塔的低秩打分(对新方子可能是一种有效的正则化)
    'bot8': dict(bottleneck=8), 'bot16': dict(bottleneck=16), 'bot32': dict(bottleneck=32),
    'bot64': dict(bottleneck=64), 'bot128': dict(bottleneck=128),
    'bot32_wd': dict(bottleneck=32, wd=1e-4, epochs=120),
}

ap = argparse.ArgumentParser()
ap.add_argument('--cfg', required=True)
ap.add_argument('--threads', type=int, default=5)
ap.add_argument('--split', default='A', choices=['A', 'B'],
                help='A=随机10%验证(新方子1264条); B=后缀80%切分(新方子3440条), 用于复验')
args = ap.parse_args()
cfg = dict(B)
cfg.update(CONFIGS[args.cfg])

features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
if args.split == 'A':
    train_ids, val_ids = split_train(labels, ratio=0.1, seed=2026)
else:
    all_train = sorted(labels)
    cut = int(len(all_train) * 0.8)
    train_ids, val_ids = all_train[:cut], all_train[cut:]
Y = np.zeros((len(val_ids), 805), dtype=np.float32)
for r, u in enumerate(val_ids):
    Y[r, list(labels[u])] = 1.0
Ytr = np.zeros((len(train_ids), 805), dtype=np.float32)
for r, u in enumerate(train_ids):
    Ytr[r, list(labels[u])] = 1.0
if args.split == 'A':
    mf = CACHE / 'novel_mx_seed2026.npy'
    if mf.exists():
        mx = np.load(mf)
    else:
        mx = novel_max_jaccard(features, labels, train_ids, val_ids)
        np.save(mf, mx)
else:
    mx = np.load(CACHE / 'novel_mx_suffix.npy')
novel = mx < 0.5 - 1e-9


def feats(ids, mode):
    parts = []
    if mode in ('both', 'mh'):
        parts.append(multihot(features, ids))
    if mode in ('both', 'bge'):
        parts.append(bge_mean(features, ids, sym_bge))
    return np.concatenate(parts, 1)


X, Xv = feats(train_ids, cfg['in_mode']), feats(val_ids, cfg['in_mode'])
if cfg['in_mode'] != 'both':
    cfg['symdrop'] = 0.0
t0 = time.time()
model = trainlib.train(X, Ytr, cfg['seed'], epochs=cfg['epochs'], hidden=cfg['hidden'],
                       dropout=cfg['dropout'], norm=cfg['norm'], wd=cfg['wd'], lr=cfg['lr'],
                       bs=cfg['bs'], symdrop=cfg['symdrop'], loss=cfg['loss'], threads=args.threads,
                       bottleneck=cfg['bottleneck'])
S = trainlib.predict(model, Xv)
fn = (2 * np.take_along_axis(Y[novel], f1_topk(S[novel]), 1).sum(1) / (5 + Y[novel].sum(1))).mean()
fa = hits_from_top(f1_topk(S), Y)
np.save(CACHE / f'sweep{args.split}_{args.cfg}.npy', S)
json.dump(dict(cfg=cfg, split=args.split, novel_f1=float(fn), all_f1=float(fa), sec=time.time() - t0),
          open(CACHE / f'sweep{args.split}_{args.cfg}.json', 'w'), ensure_ascii=False)
print('%s %-9s 新方子F1=%.5f 全验证F1=%.5f 参数量=%d (%.0fs)' % (
    args.split, args.cfg, fn, fa, sum(p.numel() for p in model.parameters()), time.time() - t0), flush=True)
