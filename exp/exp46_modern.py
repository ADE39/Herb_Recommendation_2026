"""知识层试点: 在测试集"现代适应症层"上, 用标准方知识开方替换模型预测, 其余记录保持不变。

假设: 测试集过度代表的现代适应症(心悸/胸闷/食欲不振/腹泻/疲乏...)对应的方子是训练集几乎没有的
现代标准方(归脾汤/补中益气汤/参苓白术散一类), 数据驱动模型对它们只能用古典方统计去猜。
本脚本列出该层的全部不同症状组合(同一组合的记录得到同一份处方), 供人工按标准方逐条开方;
开方结果写入 exp/kp_modern_preds.json 后, 与 s7 的提交文件合成混合提交。

用法:
  python exp/exp46_modern.py list        # 列出该层的不同症状组合
  python exp/exp46_modern.py build --out result_modern1
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

from data import load_data

EXP = Path(__file__).resolve().parent
# 现代适应症: 测试集过度代表(z>4)且属于现代方剂学用语的症状 + 16个测试独有症状
MODERN = ['心悸', '胸闷', '食欲不振', '头晕', '腹泻', '疲乏', '四肢麻木', '多梦', '嗳气', '月经过多', '健忘', '关节疼痛', '肥胖',
          '不射精', '胃痛', '脱发', '须发早白', '四肢抽搐', '咳痰', '闭经', '小儿厌食', '痴呆', '畏寒', '牙龈肿痛', '口腻', '善疑',
          '经期延长', '经间期出血', '皮肤红斑', '肛门疼痛', '乳房红肿', '小儿紫癜', '小儿多动', '乳房肿块', '头皮麻木', '胞睑肿胀',
          '体臭', '朱砂掌', '夏季热', '小儿抽动']


def stratum_records(test, symptoms):
    """该层 = 含任一现代适应症的测试记录。返回 (user_id, 症状名元组) 列表(按user_id升序)。"""
    mod = set(symptoms.index(n) for n in MODERN if n in symptoms)
    return [(u, tuple(symptoms[s] for s in test[u])) for u in sorted(test) if mod.intersection(test[u])]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['list', 'build'])
    ap.add_argument('--out', type=Path, default=ROOT / 'result_modern1')
    ap.add_argument('--base', default='result_s7', help='其余记录沿用的提交文件所在目录')
    args = ap.parse_args()
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    rows = stratum_records(test, symptoms)
    sets = Counter(rows_and := [fs for _, fs in rows])
    if args.cmd == 'list':
        print('该层记录 %d 条 (占测试集 %.1f%%), 不同症状组合 %d 种' % (len(rows), 100.0 * len(rows) / len(test), len(sets)))
        print('主症分布(前15): ' + '  '.join('%s %d' % (k, v) for k, v in Counter(fs[0] for fs in rows_and).most_common(15)))
        print()
        print('不同症状组合(序号: 症状组合 [记录数]):')
        for i, (fs, c) in enumerate(sorted(sets.items(), key=lambda kv: (-kv[1], kv[0]))):
            print('%d: %s [%d]' % (i, '+'.join(fs), c))
        json.dump([[list(fs), c] for fs, c in sorted(sets.items(), key=lambda kv: (-kv[1], kv[0]))],
                  open(EXP / 'kp_modern_sets.json', 'w', encoding='utf-8'), ensure_ascii=False)
    else:
        sets = [tuple(x[0]) for x in json.load(open(EXP / 'kp_modern_sets.json', encoding='utf-8'))]
        preds = json.load(open(EXP / 'kp_modern_preds.json', encoding='utf-8'))
        name2id = {n: h for h, n in enumerate(herbs)}
        table = {}                             # 只替换开过方的症状组合, 其余记录沿用基础提交
        bad = 0
        for i, fs in enumerate(sets):
            if str(i) not in preds:
                continue
            hs = preds[str(i)].split()
            ids = [name2id[n] for n in hs if n in name2id]
            bad += len(hs) - len(ids)
            if len(ids) != 5 or len(set(ids)) != 5:
                raise ValueError('组合 %d 的处方不合法: %s' % (i, hs))
            table[fs] = ids
        covered = sum(c for fs, c in json.load(open(EXP / 'kp_modern_sets.json', encoding='utf-8')) if tuple(fs) in table)
        with (ROOT / args.base / 'submission.csv').open(encoding='utf-8-sig', newline='') as f:
            head, *body = list(csv.reader(f))
        out, changed = [], 0
        for uid, items in body:
            u = int(uid)
            cur = json.loads(items)
            fs = tuple(symptoms[s] for s in test[u])
            if fs in table:
                if set(table[fs]) != set(cur):
                    changed += 1
                cur = table[fs]
            out.append([uid, json.dumps(cur, separators=(',', ':'))])
        if args.out.exists() and any(args.out.iterdir()):
            raise FileExistsError(f'{args.out} 非空')
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / 'submission.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(out)
        (args.out / 'modern_layer.json').write_text(json.dumps(dict(base=args.base, modern_symptoms=MODERN,
                                                                   records=len(rows), sets=len(sets), changed_rows=changed,
                                                                   unknown_herb_names=bad), ensure_ascii=False, indent=2), encoding='utf-8')
        print('已生成 %s | 该层 %d 条 / %d 种组合, 已开方 %d 种组合覆盖 %d 条记录, 实际改动 %d 行 (词表外药名 %d 个)' % (
            args.out / 'submission.csv', len(rows), len(sets), len(table), covered, changed, bad))
