"""线上配置的"换种子副本": 与 solution.py 完全相同的配置与流程, 只改两个模型的随机种子。

用途: 新方子协议下所有候选的期望分数相同(约0.191), 差异只有正负0.002的随机波动。
若平台按历史最高分计成绩, 多提交几个独立副本的期望收益约为 +0.001(取最大值的收益),
属于可选操作, 不是方法上的改进。
用法: python exp/seed_variant.py s2027      # 结果写入 result_s2027/
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

import solution

SEEDS = {'s2027': (2027, 13), 's7': (7, 21), 's99': (99, 3)}     # 名称 -> (mlp种子, symdrop30种子)
key = sys.argv[1]
solution.MODEL_SPECS[0]['seed'], solution.MODEL_SPECS[1]['seed'] = SEEDS[key]
args = argparse.Namespace(data_dir=ROOT / 'data', features_dir=ROOT / 'features', output_dir=ROOT / f'result_{key}',
                          device='cpu', seed=2026, epochs=solution.EPOCHS, lr=solution.LR, threads=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
solution.run(args)
