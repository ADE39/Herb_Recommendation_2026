"""构建外部知识特征: 把 KDHR 知识图谱中的药侧属性按药名对齐到本项目词表(805味药)。

来源(external/kdhr_sparse, 稀疏检出 KG/ 目录, **不含处方文件**):
  KG/entity/herbID.csv               9152 味药: HN编号, 药名
  KG/entity/{flavor,channel_tropism,taboo,effect,disease}ID.csv  实体表
  KG/relation/herbTO{flavor,channelTropism,taboo,effect,disease}.csv  药->实体 关系
输出 exp/cache/kg_herb.npz (行 = 本项目药ID 0..804):
  flavor (805, F) 性味多热; tropism (805, 12) 归经; taboo (805, T) 禁忌;
  effect (805, E) 功效/主治短语; disease (805, D) 病症; matched (805,) 是否按名称匹配到
用法: python -I exp/build_kg_features.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')
from data import load_data

KG = ROOT / 'external' / 'kdhr_sparse' / 'KG'


def rows(name):
    with (KG / name).open(encoding='utf-8', errors='replace', newline='') as f:
        r = csv.reader(f)
        head = next(r)
        return head, [x for x in r if x and any(v.strip() for v in x)]


def norm(s):
    return ''.join(s.split()).replace('（', '(').replace('）', ')')


if __name__ == '__main__':
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    n = len(herbs)
    _, hn = rows('entity/herbID.csv')
    name2hn = {norm(r[1]): r[0] for r in hn}
    our2hn = [name2hn.get(norm(h)) for h in herbs]
    matched = np.array([x is not None for x in our2hn])
    print('图谱药名 %d 个 | 按名称匹配到本词表: %d / %d (训练集出现过的 675 味中 %d, 测试独有 130 味中 %d)' % (
        len(name2hn), matched.sum(), n, matched[:675].sum(), matched[675:].sum()))
    print('未匹配的常见药(训练频次前200里):', ' '.join(herbs[h] for h in range(675) if not matched[h])[:200])
    out = dict(matched=matched)
    for rel, ent, key in [('relation/herbTOflavor.csv', 'entity/flavorID.csv', 'flavor'),
                          ('relation/herbTOchannelTropism.csv', 'entity/channel_tropismID.csv', 'tropism'),
                          ('relation/herbTOtaboo.csv', 'entity/tabooID.csv', 'taboo'),
                          ('relation/herbTOeffect.csv', 'entity/effectID.csv', 'effect'),
                          ('relation/herbTOdisease.csv', 'entity/diseaseID.csv', 'disease')]:
        _, ents = rows(ent)
        ent2col = {r[0]: i for i, r in enumerate(ents)}
        hn2our = {x: h for h, x in enumerate(our2hn) if x is not None}
        M = np.zeros((n, len(ents)), dtype=np.float32)
        for r in rows(rel)[1]:
            h = hn2our.get(r[-4].strip())            # 关系表列: [索引,] START_ID, END_ID, relation, TYPE
            e = ent2col.get(r[-3].strip())
            if h is not None and e is not None:
                M[h, e] = 1.0
        out[key] = M
        deg = M.sum(1)
        print('  %-8s 实体 %5d 个 | 已匹配药中平均关联 %5.1f 个, 无关联 %d 味 | 例: %s' % (
            key, M.shape[1], deg[matched].mean() if matched.any() else 0, (deg[matched] == 0).sum(),
            ' '.join(ents[i][1] for i in np.where(M[22] > 0)[0][:6])))
    np.savez(ROOT / 'exp' / 'cache' / 'kg_herb.npz', **out)
    print('已写入 exp/cache/kg_herb.npz')
