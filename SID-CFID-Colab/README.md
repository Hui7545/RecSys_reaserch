# Beauty SID / CFID 的 Colab A100 实验包

| 文件夹 | 实验 | 训练信号 |
| --- | --- | --- |
| [01_sid_baseline](01_sid_baseline/) | RQ-VAE + TIGER 基线 | 文本 SID 与 EOS |
| [02_raw_cfid](02_raw_cfid/) | 原始 CFID | 文本 SID + 原始 SASRec 向量的三位量化码 |
| [03_residual_cfid](03_residual_cfid/) | 残差 CFID | 文本 SID + 岭回归残差的三位量化码 |
| [04_shuffled_cfid](04_shuffled_cfid/) | 打乱 CFID | 文本 SID + 按训练目标频次交换商品归属的残差码 |

每组目录包含一个 `run.ipynb` 和一个 `run.py`。四组都从头训练 TIGER，共用 Beauty 8:1:1 时间切分、文本 SID 码本和实验数据包。训练集有 116,747 个监督样本。验证集有 5,664 名用户、9,492 个目标，测试集有 4,106 名用户、7,091 个目标。切分和码本明细见私有实验包的 `data/design.json`。

## 在 Google Colab 运行

1. 把已有的 `SID-CFID-Colab.zip` 上传到 Google Drive 的 `MyDrive` 根目录，再打开要运行的 Notebook。[纯 SID 基线](https://colab.research.google.com/github/Hui7545/RecSys_reaserch/blob/main/SID-CFID-Colab/01_sid_baseline/run.ipynb) · [原始 CFID](https://colab.research.google.com/github/Hui7545/RecSys_reaserch/blob/main/SID-CFID-Colab/02_raw_cfid/run.ipynb) · [残差 CFID](https://colab.research.google.com/github/Hui7545/RecSys_reaserch/blob/main/SID-CFID-Colab/03_residual_cfid/run.ipynb) · [打乱 CFID](https://colab.research.google.com/github/Hui7545/RecSys_reaserch/blob/main/SID-CFID-Colab/04_shuffled_cfid/run.ipynb)
2. 在运行时设置选择 **A100 GPU**，按顺序运行单元格。Notebook 从 GitHub 读取代码，并从 Google Drive 上的 ZIP 读取切分和码本。安装单元格使用 Colab 自带的 CUDA PyTorch，并安装原实验依赖的 Transformers 4.57.3。
3. 正式结果默认保存在 Drive 的 `SID-CFID-Colab-runs/seed-42/<组名>`。短测试写入单独的 `smoke` 路径。若 Colab 断开，在相同运行时环境下重跑同一个 Notebook，训练将从最近一次完成的轮次恢复。每个会话使用独立的输出目录。

默认正式训练使用 FP32、seed 42、批量 512、微批量 256、10,000 步预热与 150 轮上限。验证集原生 Beam-20 NDCG@10 用来选检查点，耐心值 20。三个辅助组的损失权重为 0.1。验证和测试都会输出原生与目录约束两套排名。最终的 `checkpoints/best.pth` 保存 SID 推理模型。A100 与原训练硬件的数值差异可能造成指标波动。

每组会保存 `protocol.json`、`validation-curve.json`、`validation-predictions.npz`、`test-predictions.npz` 和 `test-result.json`。预测文件中使用训练目录商品索引和数字用户编号。商品索引可用 `data/inputs/items.json` 对照。

## 命令行运行与配对比较

进入仓库的 `SID-CFID-Colab` 目录。解压已有实验包，并将其中的 `data` 目录路径赋给下面的 `DATA`。Linux GPU 环境需已有兼容 CUDA 的 PyTorch 2.6 或以上版本。

~~~bash
DATA=/path/to/unzipped/SID-CFID-Colab/data
python -m pip install -r requirements.txt
python -B 01_sid_baseline/run.py --data "$DATA"
python -B 02_raw_cfid/run.py --data "$DATA"
python -B 03_residual_cfid/run.py --data "$DATA"
python -B 04_shuffled_cfid/run.py --data "$DATA"
python -B -m shared.compare --data "$DATA"
~~~

比较入口会检查数据、码本、训练设置和预测文件，重新计算两种解码的指标及逐用户配对区间。在 Notebook 中，可运行附带的汇总单元格读取 Drive 下四组结果。汇总写入 `paired-cfid.json`。

## 重建码本

已有实验包带有冻结的 Sentence-T5 评论向量。可从这些向量重建文本 SID，并从训练期日篮子重新训练 SASRec、原始 CFID 和残差 CFID。打乱对照会用残差码本在运行时生成。四组重新训练时共用同一个重建目录。

~~~bash
python -B -m shared.rebuild_codebooks --data "$DATA" --out rebuilt-codebooks
python -B 01_sid_baseline/run.py --data rebuilt-codebooks --out runs/rebuilt/sid
python -B 02_raw_cfid/run.py --data rebuilt-codebooks --out runs/rebuilt/raw
python -B 03_residual_cfid/run.py --data rebuilt-codebooks --out runs/rebuilt/residual
python -B 04_shuffled_cfid/run.py --data rebuilt-codebooks --out runs/rebuilt/shuffled
python -B -m shared.compare --data rebuilt-codebooks --runs runs/rebuilt
~~~

源自 GrIS 和 RQ-VAE-Recommender 的组件及适用许可证见 [licenses](licenses/)。

Beauty 5-core 数据源为 Stanford SNAP 的 Amazon Reviews 2014。已有实验 ZIP 包含按时间切分的数字索引和模型向量。
