"""下载 KDHR 公开仓库中的中药知识图谱(仅药侧属性/关系, 不含任何处方记录)。

来源: https://github.com/Rao-Yulong/KDHR (Neural Networks 2022, KDHR 论文的官方仓库)
只下载 KG/ 下的实体表与关系表, 以及 805 味药的性味归经 one-hot;
**不下载 data/prescript_1195.csv**(它是包含测试集标签的全量处方数据, 使用它属于标签泄漏)。
文件经 GitHub API(base64) 获取, 写入 external/KDHR/。
用法: python exp/fetch_kdhr_kg.py
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding='utf-8')
OUT = ROOT / 'external' / 'KDHR'
FILES = ['KG/entity/herbID.csv', 'KG/entity/effectID.csv', 'KG/entity/diseaseID.csv', 'KG/entity/flavorID.csv',
         'KG/entity/channel_tropismID.csv', 'KG/entity/tabooID.csv', 'KG/relation/herbTOeffect.csv',
         'KG/relation/herbTOdisease.csv', 'KG/relation/herbTOflavor.csv', 'KG/relation/herbTOchannelTropism.csv',
         'KG/relation/herbTOtaboo.csv', 'data/herb_805_27_oneHot.npy']
API = 'https://api.github.com/repos/Rao-Yulong/KDHR'


def get(url, tries=6):
    """GitHub API 对较大文件偶发截断(IncompleteRead), 失败后重试。"""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'herb-recommendation-research'})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception as e:                      # noqa: BLE001 - 任何网络错误都重试
            print(f'  重试 {k + 1}/{tries}: {type(e).__name__}', flush=True)
    raise RuntimeError(f'下载失败: {url}')


if __name__ == '__main__':
    tree = json.loads(get(f'{API}/git/trees/main?recursive=1'))['tree']
    sha = {t['path']: t['sha'] for t in tree if t['type'] == 'blob'}
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dst = OUT / Path(f).name
        if dst.exists() and dst.stat().st_size > 0:
            print(f'已存在 {dst.name}')
            continue
        assert f in sha and 'prescript' not in f, f
        blob = json.loads(get(f'{API}/git/blobs/{sha[f]}'))
        data = base64.b64decode(blob['content'])
        dst.write_bytes(data)
        print(f'下载 {f} -> {dst.name} ({len(data)} 字节)')
