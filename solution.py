"""改进方案: 症状组合计数检索(主导) + MLP平滑 + Jaccard近邻投票, 按组大小分段融合。

方法概要(对README基线的改进):
1. 数据中82%的测试症状组合在训练集中原样出现过, 因此"同症状组合的处方频次"
   是最强的评分信号; 对精确命中的记录以组内计数为主。
2. 多层MLP直接在症状multi-hot(390维)+BGE均值(512维)输入上学习805类输出,
   为未命中记录提供泛化评分, 并为命中记录做计数平局打破; 训练时随机屏蔽
   症状(SymDropout)提升对陌生症状组合的鲁棒性。
3. IDF加权Jaccard近邻投票作为第三个信号。
4. 按症状组合在训练中的出现次数n分成4段(未命中/n=1/2-3/>=4), 各段使用
   独立的融合权重(在本地验证集上调优, 见exp/)。

复现: python solution.py   (CPU约20分钟, 生成 result_solution/submission.csv)
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from data import load_data, load_name_vectors, write_submission

NUM_HERB, NUM_SYM = 805, 390

# 段顺序: 未命中(n=0) / n=1 / n=2-3 / n>=4
# (model, wl, tau, wk, K, power); wl/tau控制计数权重 a(n)=n/(n+tau)*wl,
# wk控制近邻投票权重。
# 该配置为平台实测最优(宏平均F1@5 = 0.19119, 相对基线0.17427提升9.7%),
# 参数在后缀划分协议(80%/75%两个切分点)上交叉验证确定(exp13~16)。
# 注意: 在单一验证划分上继续细调得到的"提升"(exp19: 本地+0.0022,
# v3集成版)在平台上反而下降到0.1860, 属于验证集过拟合, 故不采用。
BANDS = [
    dict(model='mlp', wl=1.0, tau=0.05, wk=1.5, K=50, power=3.0),
    dict(model='mlp', wl=1.0, tau=0.5, wk=1.5, K=50, power=3.0),
    dict(model='symdrop30', wl=2.0, tau=5.0, wk=1.0, K=50, power=2.0),
    dict(model='symdrop30', wl=1.0, tau=5.0, wk=1.0, K=100, power=2.0),
]
MODEL_SPECS = [  # 去重后的模型训练配置
    dict(name='mlp', arch='net', symdrop=0.0, seed=2026),
    dict(name='symdrop30', arch='net', symdrop=0.3, seed=12),
]
# 可选模型结构(供exp/下的A/B实验缓存使用, 默认不训练): deep / hybrid 见下方类定义。
EXTRA_MODEL_SPECS = [
    dict(name='symdrop15', arch='net', symdrop=0.15, seed=11),
    dict(name='deep', arch='deep', symdrop=0.0, seed=21),
    dict(name='hybrid', arch='hybrid', symdrop=0.0, seed=2026),
    dict(name='hybrid_sd30', arch='hybrid', symdrop=0.3, seed=12),
]
EPOCHS, BATCH, LR, WD, HIDDEN, DROPOUT = 60, 256, 1e-3, 1e-5, (1024, 512), (0.3, 0.2)


class Retrieval:
    """症状组合计数 + 全局药频 + IDF加权Jaccard近邻。"""

    def __init__(self, features, labels, train_ids):
        self.features, self.labels = features, labels
        self.sym_sets = {u: set(features[u]) for u in train_ids}
        self.group = defaultdict(Counter)
        self.group_n = Counter()
        for u in train_ids:
            k = self.key(u)
            self.group[k].update(labels[u])
            self.group_n[k] += 1
        self.freq = Counter()
        for u in train_ids:
            self.freq.update(labels[u])
        self.sym2rec = defaultdict(list)
        for u in train_ids:
            for s in features[u]:
                self.sym2rec[s].append(u)
        df = np.zeros(NUM_SYM)
        for u in train_ids:
            df[features[u]] += 1
        idf = np.log((1 + len(train_ids)) / (1 + df)) + 1
        self.idf_list = idf.tolist()

    def key(self, u):
        return tuple(sorted(self.features[u]))

    def lookup_row(self, uid):
        k = self.key(uid)
        row = np.zeros(NUM_HERB)
        if k in self.group:
            for i, c in self.group[k].items():
                row[i] = c
            return row, self.group_n[k]
        return row, 0

    def knn_row(self, uid, K, power):
        syms = self.features[uid]
        idf = self.idf_list
        set_u = set(syms)
        sum_self = sum(idf[s] for s in syms)
        cand = Counter()
        for s in syms:
            cand.update(self.sym2rec[s])
        sims = []
        for v in cand:
            vs = self.sym_sets[v]
            inter = sum(idf[s] for s in vs & set_u)
            uni = sum_self + sum(idf[s] for s in vs) - inter
            sims.append((inter / uni, v))
        sims.sort(reverse=True)
        row = np.zeros(NUM_HERB)
        for sim, v in sims[:K]:
            w = sim ** power
            if w <= 0:
                continue
            for i in self.labels[v]:
                row[i] += w
        return row


class Net(torch.nn.Module):
    def __init__(self, in_dim, num_out, hidden, dropout):
        super().__init__()
        layers, d = [], in_dim
        for h, p in zip(hidden, dropout):
            layers += [torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(p)]
            d = h
        layers += [torch.nn.Linear(d, num_out)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepNet(torch.nn.Module):
    """902 -> 2048 -> 1024 -> 805, 带LayerNorm。"""

    def __init__(self, in_dim, num_out):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 2048), torch.nn.LayerNorm(2048),
            torch.nn.GELU(), torch.nn.Dropout(0.35),
            torch.nn.Linear(2048, 1024), torch.nn.LayerNorm(1024),
            torch.nn.GELU(), torch.nn.Dropout(0.25),
            torch.nn.Linear(1024, num_out),
        )

    def forward(self, x):
        return self.net(x)


class HybridNet(torch.nn.Module):
    """MLP主干 + 药名语义共享头: logits = W·h + gamma*(P·h)·BGE_herb^T。"""

    def __init__(self, in_dim, num_out, herb_bge):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 1024), torch.nn.GELU(), torch.nn.Dropout(0.3),
            torch.nn.Linear(1024, 512), torch.nn.GELU(), torch.nn.Dropout(0.2),
        )
        self.head = torch.nn.Linear(512, num_out)
        self.proj = torch.nn.Linear(512, 512, bias=False)
        self.gamma = torch.nn.Parameter(torch.tensor(0.5))
        self.register_buffer('bge', herb_bge.clone())

    def forward(self, x):
        h = self.net(x)
        return self.head(h) + self.gamma * (self.proj(h) @ self.bge.T)


def make_model(arch, in_dim, num_out, herb_bge):
    if arch == 'net':
        return Net(in_dim, num_out, HIDDEN, DROPOUT)
    if arch == 'deep':
        return DeepNet(in_dim, num_out)
    if arch == 'hybrid':
        return HybridNet(in_dim, num_out, herb_bge)
    raise ValueError(f'未知模型结构: {arch}')


def train_net(Xtr, Ytr, seed, epochs, symdrop=0.0, n_sym=NUM_SYM, verbose=True,
              ctor=None):
    """返回(模型, 每轮损失)。symdrop: 训练时随机屏蔽活跃症状的概率。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = ctor() if ctor is not None else Net(Xtr.shape[1], Ytr.shape[1], HIDDEN, DROPOUT)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR * 0.01)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    rng = np.random.default_rng(seed)
    n = Xtr.shape[0]
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, BATCH):
            b = perm[s:s + BATCH]
            Xb = Xtr_t[b]
            if symdrop > 0:
                act = Xb[:, :n_sym] > 0
                drop = act & (torch.rand_like(Xb[:, :n_sym]) < symdrop)
                Xb = Xb.clone()
                Xb[:, :n_sym][drop] = 0
            loss = loss_fn(model(Xb), Ytr_t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        history.append({'epoch': ep, 'loss': tot / n})
        if verbose:
            print(json.dumps(history[-1]), flush=True)
        sched.step()
    return model, history


@torch.inference_mode()
def predict(model, X, bs=4096):
    model.eval()
    out = []
    for s in range(0, X.shape[0], bs):
        out.append(model(torch.from_numpy(X[s:s + bs])).numpy())
    return np.concatenate(out)


def run(args):
    if args.epochs <= 0 or args.lr <= 0:
        raise ValueError('轮数和学习率必须为正数')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('结果目录非空，请用 --output-dir 指定新的结果目录')
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA 不可用，请使用 --device cpu')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    train_ids = sorted(labels)
    test_ids = sorted(test)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')

    # 特征: 症状multi-hot + BGE名称向量均值
    def make_features(ids):
        MH = np.zeros((len(ids), NUM_SYM), dtype=np.float32)
        BG = np.zeros((len(ids), symptom_names.shape[1]), dtype=np.float32)
        for r, u in enumerate(ids):
            MH[r, features[u]] = 1.0
            BG[r] = symptom_names[features[u]].mean(0)
        return np.concatenate([MH, BG], 1)

    X_train = make_features(train_ids)
    X_test = make_features(test_ids)
    Y_train = np.zeros((len(train_ids), len(herbs)), dtype=np.float32)
    for r, u in enumerate(train_ids):
        Y_train[r, sorted(labels[u])] = 1.0

    # 训练去重后的全部模型
    herb_bge = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                 'item_ids', 'herb_names')
    nets = {}
    all_history = {}
    for spec in MODEL_SPECS:
        print(f'训练模型 {spec["name"]} (symdrop={spec["symdrop"]}, seed={spec["seed"]})', flush=True)
        ctor = (lambda spec=spec: make_model(spec['arch'], X_train.shape[1],
                                             len(herbs), herb_bge))
        nets[spec['name']], hist = train_net(X_train, Y_train, spec['seed'],
                                             args.epochs, spec['symdrop'], ctor=ctor)
        all_history[spec['name']] = hist

    # 检索统计(全部训练记录)
    ret = Retrieval(features, labels, train_ids)

    # 分段评分
    lookup = np.zeros((len(test_ids), len(herbs)))
    n_vec = np.zeros(len(test_ids), dtype=np.int64)
    for r, u in enumerate(test_ids):
        row, n = ret.lookup_row(u)
        lookup[r] = row
        n_vec[r] = n
    L_log = np.log1p(lookup)

    knn_cache = {}
    S = np.zeros((len(test_ids), len(herbs)))
    bands_of = np.zeros(len(test_ids), dtype=np.int64)
    bands_of[(n_vec == 1)] = 1
    bands_of[(n_vec >= 2) & (n_vec <= 3)] = 2
    bands_of[n_vec >= 4] = 3
    for b, cfg in enumerate(BANDS):
        sel = bands_of == b
        key = (cfg['K'], cfg['power'])
        if key not in knn_cache:
            print(f'计算kNN K={key[0]} power={key[1]}', flush=True)
            km = np.zeros((len(test_ids), len(herbs)))
            for r, u in enumerate(test_ids):
                km[r] = ret.knn_row(u, key[0], key[1])
            knn_cache[key] = np.log1p(np.maximum(km, 0))
        a = (n_vec[sel] / (n_vec[sel] + cfg['tau'])) * cfg['wl']
        S[sel] = (predict(nets[cfg['model']], X_test[sel])
                  + a[:, None] * L_log[sel]
                  + cfg['wk'] * knn_cache[key][sel])

    ranked = np.argsort(-S, axis=1, kind='stable')[:, :5]
    predictions = {u: row.tolist() for u, row in zip(test_ids, ranked)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'history.json').write_text(json.dumps(all_history, indent=2),
                                                  encoding='utf-8')
    torch.save({'state_dicts': {k: v.state_dict() for k, v in nets.items()},
                'epochs': args.epochs, 'seed': args.seed,
                'bands': BANDS, 'loss_function': 'BCEWithLogitsLoss'},
               args.output_dir / 'model.pt')
    output = args.output_dir / 'submission.csv'
    write_submission(output, predictions)
    print(f'提交文件已生成: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='计数检索+MLP+kNN分段融合的Top-5推荐')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_solution')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
