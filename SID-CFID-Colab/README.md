# SID / CFID 的 Colab A100 实验

| Notebook | T5 训练信号 |
| --- | --- |
| [sid_baseline](01_sid_baseline/run.ipynb) | 文本 SID 和 EOS |
| [residual_cfid](03_residual_cfid/run.ipynb) | 文本 SID 和 EOS，加上 SASRec 商品向量去除文本线性成分后的三位残差码 |

两组共用冻结的数据切分和文本 SID。Colab 直接读取预训练码本，运行 T5 训练、验证和测试。Toys & Games 的文本 SID、残差 CFID 和 SASRec 在本地预训练，商品向量、码本、模型权重和训练记录随数据一起提供。[Toys & Games 数据与产物](data/Toys_and_Games/)

## 数据集

两套数据来自 Amazon Reviews 2014 的 5-core 子集。按全局 UTC 日期边界将交互约按 8:1:1 分为训练、验证和测试。历史按活跃日聚合，同一用户的验证和测试都使用其训练期历史。商品目录、文本向量和码本均来自训练期。

| 数据集 | 开始验证（UTC） | 开始测试（UTC） | 训练商品 | 训练样本 | 验证用户 / 目标 | 测试用户 / 目标 | 数据目录 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Beauty | 2014-03-07 | 2014-05-14 | 11,775 | 116,747 | 5,664 / 9,492 | 4,106 / 7,091 | 独立 ZIP 的 `data/` |
| Toys & Games | 2014-01-08 | 2014-03-20 | 11,636 | 95,353 | 4,595 / 9,179 | 3,765 / 6,594 | [data/Toys_and_Games/](data/Toys_and_Games/design.json) |

Toys 的 SASRec 在第 18 轮取得最高验证 Recall@10（2.8718%）和对应的 NDCG@10（1.6957%），第 28 轮早停。[SASRec 训练记录](data/Toys_and_Games/cfid/sasrec/training.json)

## 在 Google Colab 运行

1. 将最新版 `SID-CFID-Colab.zip` 上传到 Google Drive 的 `MyDrive` 根目录。独立实验包支持 Beauty 和 Toys。训练 Toys 时也可上传 GitHub 主分支的 `RecSys_reaserch-main.zip`，它包含 Toys 训练所需的预处理数据和权重。若两个 ZIP 都存在，Toys 会读取修改时间较新的文件。Beauty 读取独立实验包。[下载 GitHub Toys 实验包](https://github.com/Hui7545/RecSys_reaserch/archive/refs/heads/main.zip)
2. 从 ZIP 中取出所选实验的 `run.ipynb`，在 Colab 中上传并打开。将运行时设置为 **A100 GPU**，在第一个单元格选择 **Toys_and_Games**（默认）或 **Beauty**。按顺序运行前三个步骤。安装步骤使用 Colab 自带的 CUDA PyTorch，并安装 Transformers 4.57.3 和 NumPy。
3. 正式结果保存在 Drive 的 `SID-CFID-Colab-runs/<数据集>/seed-42/<sid 或 residual>`。同一数据集的两组正式结果完成后，在任意 Notebook 运行可选的配对比较。短测试可启用 `SMOKE`，结果保存在该数据集的 `smoke` 目录。

默认训练使用 FP32、seed 42、批量 512、微批量 256、10,000 步预热和 150 轮上限。残差 CFID 的辅助损失权重为 0.1。检查点按验证集原生 Beam-20 NDCG@10 选择，耐心值为 20。Colab 断开后，用同一数据集、运行名称、代码包和运行时配置重新运行，可从最近完成的轮次继续。

每组写入 `protocol.json`、`validation-curve.json`、`validation-predictions.npz`、`test-predictions.npz` 和 `test-result.json`，并在 `checkpoints/best.pth` 保存选中的 T5 权重。验证和测试包含原生和目录约束两套排名。预测文件中的商品索引对应所选数据集的 `inputs/items.json`。配对比较会重新计算指标和逐用户配对区间，结果写入对应数据集运行目录中的 `paired-cfid.json`。

## 本地训练 T5

在 `SID-CFID-Colab` 根目录执行。正式训练使用已有兼容 CUDA 的 PyTorch 2.6 或以上版本。

~~~bash
python -m pip install -r requirements-colab.txt
python -B 01_sid_baseline/run.py --dataset Toys_and_Games
python -B 03_residual_cfid/run.py --dataset Toys_and_Games
python -B -m shared.compare --dataset Toys_and_Games
~~~

从独立实验包运行 Beauty 时，在三条命令中统一使用 `--dataset Beauty`。如果代码来自 GitHub 主分支，先解压独立实验包，在三条命令中加上 `--data /path/to/SID-CFID-Colab/data` 指向 Beauty 数据。默认结果目录为 `runs/<数据集>/seed-42`。短测试可给训练命令添加 `--smoke`，或用 `--device cpu --smoke` 在 CPU 上检查两种解码。

## 本地复现预训练产物

独立实验包带有重建所需的训练期 Sentence-T5 向量和交互。下列命令在独立实验包解压目录执行。使用 GitHub 主分支的代码时，给重建命令加上 `--data /path/to/SID-CFID-Colab/data/Toys_and_Games`，或按下文重新准备输入。默认每套码本训练 60,000 步，SASRec 按验证集 Recall@10 选择检查点。

~~~bash
python -m pip install -r requirements.txt
python -B -m shared.rebuild_codebooks --dataset Toys_and_Games --out rebuilt-codebooks/Toys_and_Games
python -B 01_sid_baseline/run.py --data rebuilt-codebooks/Toys_and_Games --out runs/rebuilt/toys/sid
python -B 03_residual_cfid/run.py --data rebuilt-codebooks/Toys_and_Games --out runs/rebuilt/toys/residual
python -B -m shared.compare --data rebuilt-codebooks/Toys_and_Games --runs runs/rebuilt/toys
~~~

如需从原始数据重建 Toys 切分与文本向量，准备 Amazon 2014 Toys & Games 5-core 评论归档及本地 Sentence-T5-base 快照。每件商品使用训练期最早的非空评论，编码器修订为 fc5d4628481afbbaaacd7af6bb07cf9d3865f781。[Amazon Reviews 2014 数据说明](https://jmcauley.ucsd.edu/data/amazon/links.html) · [Toys & Games 5-core 下载](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Toys_and_Games_5.json.gz) · [Sentence-T5-base 快照](https://huggingface.co/sentence-transformers/sentence-t5-base/tree/fc5d4628481afbbaaacd7af6bb07cf9d3865f781)

~~~bash
python -m pip install -r requirements.txt sentence-transformers==5.1.0
python -B -m shared.prepare_toys \
  --reviews /path/to/reviews_Toys_and_Games_5.json.gz \
  --encoder /path/to/local/snapshots/fc5d4628481afbbaaacd7af6bb07cf9d3865f781 \
  --out /path/to/toys-inputs
python -B -m shared.rebuild_codebooks --dataset Toys_and_Games \
  --data /path/to/toys-inputs --out rebuilt-codebooks/Toys_and_Games
~~~

源自 GrIS 和 RQ-VAE-Recommender 的组件及适用许可证见 [licenses](licenses/)。
