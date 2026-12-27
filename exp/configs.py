"""模型配置表: 扫描(exp33)与最终集成(exp/final_ensemble.py)共用。

每个配置覆盖 BASE 中的对应项; in_mode 为输入表示(both=multi-hot+BGE均值, mh=仅multi-hot, bge=仅BGE均值),
loss 为损失(bce / softmax / pw20 成对加权 / t09 温度sigmoid), bottleneck 为输出层低秩瓶颈维度。
所有配置固定轮次、不早停, 与生产环境(solution.py)一致。
"""
BASE = dict(hidden=(1024, 512), dropout=(0.3, 0.2), norm=None, wd=1e-5, lr=1e-3, bs=256,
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
    'bot8': dict(bottleneck=8), 'bot16': dict(bottleneck=16), 'bot32': dict(bottleneck=32),
    'bot64': dict(bottleneck=64), 'bot128': dict(bottleneck=128),
    'bot32_wd': dict(bottleneck=32, wd=1e-4, epochs=120),
}
MLP_FAMILY = sorted(CONFIGS)          # 集成成员: 全部28个配置(同一种子, 结构/正则/输入/损失各异)
