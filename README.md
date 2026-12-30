# SID / CFID 的 Colab A100 实验

在 Beauty 或 Toys & Games 上训练 TIGER，比较文本 SID 基线与残差 CFID 辅助监督。仓库提供 Toys & Games 的冻结切分、两套码本和 SASRec 权重，Colab 可以直接开始 T5 训练。Beauty 使用独立的 `SID-CFID-Colab.zip` 实验包。

- [sid_baseline Notebook](SID-CFID-Colab/01_sid_baseline/run.ipynb)
- [residual_cfid Notebook](SID-CFID-Colab/03_residual_cfid/run.ipynb)

将实验 ZIP 上传到 Google Drive 的 `MyDrive`，在 Colab 打开对应 Notebook，选择 A100 GPU 和数据集，然后按顺序运行。[下载 Toys 实验包](https://github.com/Hui7545/RecSys_reaserch/archive/refs/heads/main.zip) · [运行说明与本地复现](SID-CFID-Colab/README.md)
