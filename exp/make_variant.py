"""从测试集信号缓存秒级生成分段融合提交文件, 供平台单变量A/B实验。

用法:
  python exp/make_variant.py --tag base
  python exp/make_variant.py --tag b4_wl0 --set 4.wl=0
  python exp/make_variant.py --tag fb_wk2 --set 0.wk=2.0

段编号: 0=未命中(n=0) 1=n=1 2=n=2-3 3=n>=4
段内可调字段: model / wl / tau / wk / knn
  knn 取值: K50_p3 / K50_p2 / K100_p2 / K200_p2
  model 取值: mlp / symdrop30 / symdrop15 / deep / hybrid / hybrid_sd30
输出: exp/ab/<tag>/submission.csv, 并打印与base不同的记录数。
平台分数记录在 exp/ab_log.json (由人回填 score 字段)。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np

from data import write_submission

EXP = Path(__file__).resolve().parent
CACHE = EXP / 'cache' / 'test_signals.npz'
AB_DIR = EXP / 'ab'
BAND_NAMES = ['未命中(n=0)', 'n=1', 'n=2-3', 'n>=4']
BASE = [  # 平台实测最优 0.19119
    dict(model='mlp', wl=1.0, tau=0.05, wk=1.5, knn='K50_p3'),
    dict(model='mlp', wl=1.0, tau=0.5, wk=1.5, knn='K50_p3'),
    dict(model='symdrop30', wl=2.0, tau=5.0, wk=1.0, knn='K50_p2'),
    dict(model='symdrop30', wl=1.0, tau=5.0, wk=1.0, knn='K100_p2'),
]


def compose(spec, z):
    n_vec = z['n_vec']
    L = z['L_log']
    S = np.zeros(L.shape)
    bands_of = np.zeros(len(n_vec), dtype=np.int64)
    bands_of[n_vec == 1] = 1
    bands_of[(n_vec >= 2) & (n_vec <= 3)] = 2
    bands_of[n_vec >= 4] = 3
    for b, cfg in enumerate(spec):
        sel = bands_of == b
        a = (n_vec[sel] / (n_vec[sel] + cfg['tau'])) * cfg['wl']
        S[sel] = (z[f'model_{cfg["model"]}'][sel] + (a[:, None] * L[sel])
                  + cfg['wk'] * z[f'knn_{cfg["knn"]}'][sel])
    return S, bands_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--set', action='append', default=[], help='段.字段=值, 可多次')
    args = ap.parse_args()
    z = np.load(CACHE)
    spec = [dict(c) for c in BASE]
    for item in args.set:
        key, val = item.split('=')
        b, field = key.split('.')
        b = int(b)
        if field in ('wl', 'tau', 'wk'):
            spec[b][field] = float(val)
        else:
            spec[b][field] = val
    S, bands_of = compose(spec, z)
    ranked = np.argsort(-S, axis=1, kind='stable')[:, :5]
    predictions = {int(u): row.tolist() for u, row in zip(z['test_ids'], ranked)}

    out_dir = AB_DIR / args.tag
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'{out_dir} 非空, 请换 --tag')
    out_dir.mkdir(parents=True, exist_ok=True)
    write_submission(out_dir / 'submission.csv', predictions)
    (out_dir / 'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=1),
                                       encoding='utf-8')

    # 与base的差异统计
    Sb, _ = compose(BASE, z)
    rb = np.argsort(-Sb, axis=1, kind='stable')[:, :5]
    changed = (ranked != rb).any(1)
    msg = [f'[{args.tag}] 输出 {out_dir / "submission.csv"}']
    for b in range(4):
        if spec[b] != BASE[b]:
            msg.append(f'  段{b}({BAND_NAMES[b]}, 占{100*(bands_of == b).mean():.1f}%): '
                       f'{BASE[b]} -> {spec[b]}')
    msg.append(f'  与base相比 {changed.sum()} 条记录的推荐发生变化')
    print('\n'.join(msg), flush=True)


if __name__ == '__main__':
    main()
