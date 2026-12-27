# 中药处方推荐算法竞赛 2026

根据一条记录的症状，从805种候选中药中推荐5味药。运行基线后生成 `result/submission.csv`，上传该文件到竞赛平台。

比赛时间（北京时间）为 **2026/11/16 19:00 至 2026/12/20 23:59**。

## 运行

创建并激活环境：

```bash
conda create -n herb2026 python=3.12.2 pip -y
conda activate herb2026
python --version
```

确认显示 `Python 3.12.2`。进入 `Herb_Recommendation_2026` 目录，安装依赖并运行：

```bash
python -m pip install --upgrade pip -i https://pypi.org/simple
python -m pip install -r requirements.txt --only-binary=:all: -i https://pypi.org/simple
python baseline.py
```


安装依赖需要联网下载；运行基线不需要下载BGE模型。预计算的名称向量已随包提供。

默认使用CPU、随机种子2026，在全部训练记录上训练50轮，不额外划验证集，不做早停或最佳模型选择。
训练过程中打印BCE损失，结束后使用最后一轮模型预测测试集。
预计算的名称向量已随包提供，安装依赖后即可开始训练。已配置CUDA版PyTorch时，可加 `--device cuda` 使用GPU。

| 运行后生成 | 用途 |
| --- | --- |
| result/submission.csv | **上传平台的文件**，包含全部测试记录的Top-5推荐 |
| result/model.pt | 模型权重及基本训练参数 |
| result/history.json | 每轮训练损失 |

结果目录非空时程序会停止，避免覆盖。再次实验请指定其他结果目录：

```bash
python baseline.py --output-dir result_run2
```

仅检查环境和输出流程，可运行一轮：

```bash
python baseline.py --epochs 1 --output-dir result_quick
```

## 数据

训练集与测试集按**整条处方记录**划分，比例为8:2，共33,765条记录。
数据目录只包含以下五个CSV文件，编码为UTF-8 BOM，列表字段为JSON整数数组：

| 文件 | 字段 | 数据量 | 含义 |
| --- | --- | ---: | --- |
| data/user_features.csv | user_id, symptom_ids | 33,765行 | 全体记录的症状特征，没有用药标签 |
| data/items.csv | item_id, herb_name | 805行 | 候选中药词表 |
| data/symptoms.csv | symptom_id, symptom_name | 390行 | 症状词表 |
| data/train_interactions.csv | user_id, item_id | 175,943行 | 27,012条训练记录的正交互，每行表示标签为1 |
| data/test.csv | user_id, symptom_ids | 6,753行 | 测试记录及症状 |



## 基线

症状侧将每个症状的32维ID向量与512维名称向量拼接为544维，对有效症状取平均，
再经过 `Linear(544,32) → ReLU → Linear(32,32)`，得到32维处方记录向量。
药品侧将32维ID向量与512维名称向量拼接，经独立的同结构两层全连接网络，得到32维药品向量。
两侧向量以内积匹配，对全部805种候选药品打分，取Top-5。

`features/symptom_bge.npz` 提供390个症状名向量，`features/herb_bge.npz` 提供805个药名向量，每个向量512维。
向量由 `BAAI/bge-small-zh-v1.5` 对词表中的名称编码得到，版本为 `7999e1d3359715c523056ef9478215996d62a620`。
训练时固定名称向量，更新ID Embedding和两个塔的全连接层。
优化器为Adam，学习率0.001，batch size为256，固定训练50轮。
默认CPU配置在平台测试集上的实测宏平均 F1@5 为 **0.17427**，与排行榜的基线参照一致。

使用多标签二元交叉熵 `BCEWithLogitsLoss`，每批输入为：

- `logits`：模型对全部805种药品输出的分数，形状为`[batch_size,805]`。
- `target`：根据训练交互构造的0/1标签，形状同上。

令 `p_ui=sigmoid(logit_ui)`、`y_ui∈{0,1}`：
`L=-mean[y_ui*log(p_ui)+(1-y_ui)*log(1-p_ui)]`，在批量和全部药品维度上取平均。
代码调用 `loss_fn(logits,target)`，不要预先做sigmoid。预测时直接取logits最高的5个药品ID，同分按ID升序。

| 代码文件 | 职责 |
| --- | --- |
| baseline.py | 参数、训练循环、预测、输出提交CSV |
| model.py | ID Embedding、名称拼接、症状平均池化、两层FC双塔及内积打分 |
| data.py | 数据与名称向量读取、词表对齐、0/1标签、CSV输出及训练集划分辅助函数 |
| metrics.py | 逐记录平均F1@5函数，供自行划验证集时使用 |



## 提交与评分

提交CSV必须带表头，每条测试记录恰好一行，示例如下（药品ID仅为格式示例）：

```csv
user_id,item_ids
27012,"[12,4,8,90,31]"
27013,"[7,2,11,35,80]"
```

必须覆盖 `test.csv` 中全部user_id，不能缺失、重复或额外添加记录。
每行恰好推荐5个不同的合法中药ID，按推荐优先级排列。不要增加行索引。
使用基线的CSV输出函数即可正确处理包含逗号的数组字段。

主指标为按处方记录做宏平均的F1@5，越高越好。
对每条测试记录u，设完整真实处方集合为G_u，Top-5推荐命中数为h_u：

`P_u=h_u/5`，`R_u=h_u/|G_u|`，
`F1@5_u=2*P_u*R_u/(P_u+R_u)=2*h_u/(5+|G_u|)`。未命中时，该记录得分为0。

令U_test为全部测试记录的集合，最终得分为 `F1@5=(1/|U_test|)*sum(F1@5_u for u in U_test)`。
每条记录在平均中权重相同。
真实处方不截断为5味药，推荐列表内重新排序不影响F1@5。
本地默认只输出训练损失，测试集F1@5需上传平台获取。

`SHA256SUMS.txt`用于检查发布文件是否完整。固定同一软硬件与seed时启用确定性计算，跨平台不保证逐位相同。
