"""多种子集成: 把"线上配方"的多个换种子成员平均, 再做与 solution.py 相同的分段融合。

线上配方每换一次种子, 平台分只在正负0.002内波动(2026/12 -> 0.19119, 7/21 -> 0.19185)。
单个成员的好坏是抽签; 把 k 个成员的logit平均, 期望不变而方差消失, 通常还略有净增益。
本脚本的两个子命令:
  validate   在新方子协议(划分A)上比较: 单个成员对 / 多成员平均, 以及是否叠加分段查表/kNN
  build      用全量训练数据训练出的成员(测试集logit)合成提交文件
成员来源(exp/cache): seedens_{split}_{tag}_{role}.npy; 另外两个现成来源:
  'prod' 取自 test_signals.npz(即线上提交文件的模型), 's7'/'s2027' 取自 result_*/model.pt。

用法:
  python exp/seedens_compose.py validate
  python exp/seedens_compose.py build --runs prod,s7,s2027 --out result_seedens3
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

import solution
from data import load_data, load_name_vectors, split_train, write_submission
from framework import f1_topk, load_all

CACHE = Path(__file__).resolve().parent / 'cache'
BANDS = [(1.0, 0.05, 1.5, 50, 3.0), (1.0, 0.5, 1.5, 50, 3.0), (2.0, 5.0, 1.0, 50, 2.0), (1.0, 5.0, 1.0, 100, 2.0)]
ROLES = ('mlp', 'sd30')


def bands_of(n_vec):
    b = np.zeros(len(n_vec), dtype=np.int64)
    b[n_vec == 1] = 1
    b[(n_vec >= 2) & (n_vec <= 3)] = 2
    b[n_vec >= 4] = 3
    return b


def retrieval(L_log, n_vec, knn):
    """与 solution.run 一致的分段检索项(不含模型分量)。knn: {(K, power): 已做log1p的投票矩阵}"""
    bands, R = bands_of(n_vec), np.zeros_like(L_log)
    for b, (wl, tau, wk, K, power) in enumerate(BANDS):
        sel = bands == b
        a = n_vec[sel] / (n_vec[sel] + tau) * wl
        R[sel] = a[:, None] * L_log[sel] + wk * knn[(K, power)][sel]
    return R, bands


def pair_score(run, bands, znorm=False):
    """一个"成员对"的模型分量: 前两段用 mlp, 后两段用 symdrop30(与线上一致)。"""
    M = np.zeros(run['mlp'].shape)
    for role, sel in (('mlp', bands <= 1), ('sd30', bands >= 2)):
        S = run[role].astype(np.float64)
        if znorm:
            S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6) * run['mlp'].std(1).mean()
        M[sel] = S[sel]
    return M


def validate(args):
    features, labels, test, herbs, symptoms, sym_bge, herb_bge = load_all()
    _, val_ids = split_train(labels, ratio=0.1, seed=2026)
    Y = np.zeros((len(val_ids), 805), dtype=np.float32)
    for r, u in enumerate(val_ids):
        Y[r, list(labels[u])] = 1.0
    novel = np.load(CACHE / 'novel_mx_seed2026.npy') < 0.5 - 1e-9
    Yn, gn = Y[novel], Y[novel].sum(1)
    z = np.load(CACHE / 'retr_seed2026_0.1.npz')
    knn = {(K, p): np.load(CACHE / f'knn_K{K}_p{p}_idf1_seed2026.npy') for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
    R, bands = retrieval(z['L_log'], z['n_vec'], knn)
    runs = {}
    for tag in args.runs.split(','):
        if tag == 'p12':                       # 两个角色都是种子12(扫描缓存里的固定轮次模型)
            runs[tag] = {'mlp': np.load(CACHE / 'sweepA_sd0.npy'), 'sd30': np.load(CACHE / 'sweepA_base.npy')}
        elif tag == 'prodA':                   # 线上的种子组合(2026, 12): mlp为solution训练器产出, symdrop30取扫描缓存
            runs[tag] = {'mlp': np.load(CACHE / 'seedens_A_prodA_mlp.npy'), 'sd30': np.load(CACHE / 'sweepA_base.npy')}
        else:
            runs[tag] = {role: np.load(CACHE / f'seedens_A_{tag}_{role}.npy') for role in ROLES}

    def f1(S):
        return (2 * np.take_along_axis(Yn, f1_topk(S[novel]), 1).sum(1) / (5 + gn))

    def show(name, S):
        v = f1(S)
        print('   %-34s %.5f' % (name, v.mean()), flush=True)
        return v

    print('划分A 新方子 %d 条 | 成员对: %s' % (novel.sum(), ', '.join(runs)))
    print(' (每个成员对 = mlp + symdrop30 两个模型, 分段使用)')
    singles, singles_r = [], []
    print('单个成员对:')
    for tag, run in runs.items():
        M = pair_score(run, bands)
        show(tag + ' 纯模型', M)
        singles_r.append(show(tag + ' +分段查表/kNN', M + R))
    print('多种子平均(原始logit平均):')
    tags = list(runs)
    M_all = sum(pair_score(runs[t], bands) for t in tags) / len(tags)
    show('全部%d对 平均 纯模型' % len(tags), M_all)
    v_all = show('全部%d对 平均 +分段查表/kNN' % len(tags), M_all + R)
    for i, j in [(a, b) for a in range(len(tags)) for b in range(a + 1, len(tags))]:
        M2 = (pair_score(runs[tags[i]], bands) + pair_score(runs[tags[j]], bands)) / 2
        show('%s+%s 平均 +分段查表/kNN' % (tags[i], tags[j]), M2 + R)
    Mz = sum(pair_score(runs[t], bands, znorm=True) for t in tags) / len(tags)
    show('全部%d对 z平均 +分段查表/kNN' % len(tags), Mz + R)
    print()
    mean_single = np.mean([v.mean() for v in singles_r])
    d = v_all - np.mean([v for v in singles_r], axis=0)        # 逐记录: 平均 - 各单成员的均值
    print('单成员对的均值 %.5f | %d对平均 %.5f | 增益 %+.5f (逐记录配对标准误 %.5f)' % (
        mean_single, len(tags), v_all.mean(), v_all.mean() - mean_single, d.std(ddof=1) / np.sqrt(len(d))))
    print('增益是否来自检索项: 平均后纯模型 %.5f -> 加检索 %.5f' % (f1(M_all).mean(), f1(M_all + R).mean()))


def load_full_run(tag, X_test, z):
    """全量成员对的测试集logit: 现成来源或 seedens_full_* 缓存。"""
    if tag == 'prod':
        return {'mlp': z['model_mlp'].astype(np.float32), 'sd30': z['model_symdrop30'].astype(np.float32)}
    if tag.startswith('iw'):                   # 重要性加权训练的成员对, 如 iw1@7/21, iw0.5@2026/12 (exp45_iw.py 产出)
        power, seeds = tag[2:].split('@')
        a, b = seeds.split('/')
        return {'mlp': np.load(CACHE / f'iw_full_p{power}_mlp_s{a}.npy'), 'sd30': np.load(CACHE / f'iw_full_p{power}_sd30_s{b}.npy')}
    d = ROOT / f'result_{tag}'
    if (d / 'model.pt').exists():
        ck = torch.load(d / 'model.pt', map_location='cpu', weights_only=False)
        out = {}
        for role, key in zip(ROLES, ('mlp', 'symdrop30')):
            net = solution.Net(X_test.shape[1], 805, solution.HIDDEN, solution.DROPOUT)
            net.load_state_dict(ck['state_dicts'][key])
            out[role] = solution.predict(net, X_test).astype(np.float32)
        return out
    return {role: np.load(CACHE / f'seedens_full_{tag}_{role}.npy') for role in ROLES}


def build(args):
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    symptom_names = load_name_vectors(ROOT / 'features' / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    test_ids = sorted(test)
    MH = np.zeros((len(test_ids), solution.NUM_SYM), dtype=np.float32)
    BG = np.zeros((len(test_ids), symptom_names.shape[1]), dtype=np.float32)
    for r, u in enumerate(test_ids):
        MH[r, test[u]] = 1.0
        BG[r] = symptom_names[test[u]].mean(0)
    X_test = np.concatenate([MH, BG], 1)
    z = np.load(CACHE / 'test_signals.npz')
    assert z['test_ids'].tolist() == test_ids, '缓存与test.csv的记录顺序不一致'
    knn = {(K, p): z[f'knn_K{K}_p{int(p)}'] for K, p in [(50, 3.0), (50, 2.0), (100, 2.0)]}
    R, bands = retrieval(z['L_log'], z['n_vec'], knn)
    tags = args.runs.split(',')
    M = sum(pair_score(load_full_run(t, X_test, z), bands) for t in tags) / len(tags)
    ranked = np.argsort(-(M + R), axis=1, kind='stable')[:, :5]
    predictions = {int(u): row.tolist() for u, row in zip(test_ids, ranked)}
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f'{args.out} 非空')
    args.out.mkdir(parents=True, exist_ok=True)
    write_submission(args.out / 'submission.csv', predictions)
    (args.out / 'ensemble.json').write_text(json.dumps(dict(runs=tags, bands=BANDS), ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已生成 {args.out / "submission.csv"} | 成员对 {len(tags)} 个: {tags}')
    for ref in ['result_env_check', 'result_s7', 'result_s2027']:
        p = ROOT / ref / 'submission.csv'
        if p.exists():
            with p.open(encoding='utf-8-sig', newline='') as f:
                rows = {int(a): set(json.loads(b)) for a, b in list(csv.reader(f))[1:]}
            ov = np.mean([len(rows[u] & set(predictions[u])) for u in rows])
            print('   与 %s(%s) 平均重叠 %.2f/5' % (ref, '0.19119' if ref == 'result_env_check' else ('0.19185' if ref == 'result_s7' else '未提交'), ov))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='线上配方的多种子集成')
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--runs', default='prodA,s7,s2027,p12')
    v.set_defaults(fn=validate)
    b = sub.add_parser('build')
    b.add_argument('--runs', default='prod,s7,s2027')
    b.add_argument('--out', type=Path, default=ROOT / 'result_seedens3')
    b.set_defaults(fn=build)
    a = ap.parse_args()
    a.fn(a)
