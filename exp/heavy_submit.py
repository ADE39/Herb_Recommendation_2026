"""生成"重计数参数版"提交文件 (exp9参数), 用于平台协议判别实验。

复用solution.py全部流程, 仅替换BANDS/MODEL_SPECS。
输出: result_heavy/submission.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

import solution

# exp9 随机协议最优参数(计数重)
solution.BANDS = [
    dict(model='symdrop30', wl=4.0, tau=0.05, wk=0.5, K=50, power=3.0),
    dict(model='symdrop30', wl=16.0, tau=0.05, wk=1.5, K=100, power=2.0),
    dict(model='symdrop15', wl=8.0, tau=2.0, wk=0.5, K=100, power=2.0),
    dict(model='mlp', wl=4.0, tau=2.0, wk=0.75, K=50, power=2.0),
]
solution.MODEL_SPECS = [
    dict(name='mlp', symdrop=0.0, seed=2026),
    dict(name='symdrop15', symdrop=0.15, seed=11),
    dict(name='symdrop30', symdrop=0.3, seed=12),
]

args = argparse.Namespace(
    data_dir=ROOT / 'data', features_dir=ROOT / 'features',
    output_dir=ROOT / 'result_heavy', device='cpu', seed=2026,
    epochs=solution.EPOCHS, lr=solution.LR, threads=6,
)
solution.run(args)
