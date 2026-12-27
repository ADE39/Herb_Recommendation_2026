"""核查: 训练集中异常稀少的"现代常用药", 以及它们仅有的几条记录长什么样。

若某些在现代方剂中极常用的药在本训练集中几乎不出现, 而其仅有的记录呈现代标准方形态
(如补中益气汤/归脾汤), 说明语料里存在一批现代方, 且绝大部分被划入了测试集 ——
这些药在测试标签中的出现率会远高于训练集, 而数据驱动模型对它们的概率恒为 0。
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

from data import load_data

features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
tr = sorted(labels)
hf = Counter()
first = {}
for i, u in enumerate(tr):
    for h in labels[u]:
        hf[h] += 1
        first.setdefault(h, i)
name = {n: h for h, n in enumerate(herbs)}
MODERN = ['黄芪', '党参', '太子参', '丹参', '三七', '天麻', '钩藤', '酸枣仁', '远志', '龙骨', '牡蛎', '女贞子', '墨旱莲', '黄精', '玉竹',
          '石斛', '沙参', '麦冬', '五味子', '山茱萸', '泽泻', '牡丹皮', '桂枝', '大枣', '葛根', '桃仁', '红花', '益母草', '郁金',
          '延胡索', '鸡血藤', '杜仲', '续断', '桑寄生', '独活', '羌活', '薄荷', '蝉蜕', '辛夷', '苍耳子', '石膏', '知母', '栀子',
          '黄柏', '龙胆', '生地黄', '玄参', '天花粉', '白茅根', '地榆', '槐花', '仙鹤草', '蒲黄', '茜草', '白及', '枸杞子', '菊花',
          '决明子', '何首乌', '白扁豆', '薏苡仁', '木香', '香附', '砂仁', '枳实', '厚朴', '神曲', '山楂', '麦芽', '莱菔子', '连翘',
          '金银花', '板蓝根', '鱼腥草', '蒲公英', '紫花地丁', '青蒿', '地骨皮', '银柴胡', '白薇', '秦艽', '防己', '木瓜', '五加皮',
          '桑枝', '丝瓜络', '艾叶', '川芎', '乳香', '没药', '三棱', '莪术', '水蛭', '穿山甲', '王不留行', '地龙', '僵蚕', '全蝎',
          '蜈蚣', '石菖蒲', '柏子仁', '合欢皮', '夜交藤', '茯神', '山药', '莲子', '芡实', '金樱子', '桑螵蛸', '覆盆子', '菟丝子',
          '肉苁蓉', '巴戟天', '淫羊藿', '仙茅', '补骨脂', '益智仁', '锁阳', '紫河车', '阿胶', '龟甲', '鳖甲', '鹿茸']
print('现代常用语的训练频次(升序, 仅列出频次<=300的):')
rare = sorted(((hf[name[n]] if n in name else -1), n) for n in MODERN)
print('   ' + '  '.join('%s:%s' % (n, hf[name[n]] if n in name else '不在词表') for c, n in rare if c <= 300))
print('   (对照) 甘草 %d  当归 %d  茯苓 %d  人参 %d  白术 %d' % tuple(hf[name[n]] for n in ['甘草', '当归', '茯苓', '人参', '白术']))
print()
for n in ['黄芪', '太子参', '三七', '天麻']:
    if n not in name:
        continue
    h = name[n]
    rows = [u for u in tr if h in labels[u]]
    print('%s (ID %d, 训练 %d 条, 首次出现于训练序列第 %d 条):' % (n, h, len(rows), first[h]))
    for u in rows[:6]:
        print('   #%d %s -> %s' % (u, '+'.join(symptoms[s] for s in features[u]), ' '.join(sorted((herbs[x] for x in labels[u]), key=herbs.index))))
# 训练序列里"现代方"的大致位置分布: 以含党参的记录为代理
dp = name.get('党参')
if dp is not None:
    pos = [i for i, u in enumerate(tr) if dp in labels[u]]
    hist = np.histogram(pos, bins=10, range=(0, len(tr)))[0]
    print()
    print('含党参的 %d 条记录在训练序列(十等分)中的分布: %s' % (len(pos), hist.tolist()))
pos = [i for i, u in enumerate(tr) if any(s == symptoms.index('心悸') for s in features[u])]
hist = np.histogram(pos, bins=10, range=(0, len(tr)))[0]
print('含"心悸"的 %d 条记录在训练序列(十等分)中的分布: %s' % (len(pos), hist.tolist()))
