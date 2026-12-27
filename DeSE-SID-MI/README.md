# Beauty 上的 DeSE-SID 前缀互信息实验

三个码本种子的对照显示，互信息项降低了商品的软分配熵，导出硬前缀的测试可预测性没有稳定提高。种子 42 的 T5 重放中，改进三在束宽 20 时多保留了 70 条正确的四位前缀，最终 Top-10 少命中 26 人，配对检验 $p=0.492$。 [原因分析与复现](diagnostics/README.md) · [训练轨迹图](diagnostics/results/trajectory.png) · [诊断统计](diagnostics/results/summary.json)

本目录复用 [DeSE-SID](../DeSE-SID) 的 Beauty 5-core 缓存、冻结的 Sentence-T5-base 向量、ASS、结构熵、边重构、抗坍塌正则与导出规则。码本配置来自[上次种子 42 的训练记录](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/training.json)，新增参数为 `--mi-weight 0.05`。

## 码本目标

用每位用户倒数第二次交互做验证，最后一次做测试。取剩余序列的有向相邻商品计数 $T_{ij}$，上下文 $X$ 是上一件商品，目标 $Y$ 是下一件商品。共有 131,413 次训练转移和 114,582 对不同的有向商品对。结构熵继续使用二值无向行为图加语义图。互信息分支保留方向和次数。

令 $p_i=\sum_j T_{ij}/\sum_{u,v}T_{uv}$，$P_{ij}=T_{ij}/\sum_jT_{ij}$。零出度行的权重和条件概率均为零。$C_l$ 为商品到第 $l$ 级簇的累计软分配，$Q_l=PC_l$。训练采用以 2 为底的熵，四级前缀等权。

$$
L=L_{\mathrm{DeSE\text{-}SID}}-0.05\sum_{l=1}^4
\left[H(p^\top Q_l)-\sum_i p_i H(Q_l[i,:])\right].
$$

[实现](main.py) 先算最细层 $P S_1$，再依次乘 $S_2,S_3,S_4$ 得到粗层分布。软分配链中，给定当前簇，其祖先与上一件商品条件独立，所以该簇与上下文的互信息等于对应整段软前缀的互信息。日志按粗到细记录各层互信息。第五位沿用桶内商品序号。TIGER 仍使用最多 20 件历史商品。

## 复现

在本目录使用原实验环境。复跑时给码本指定新的输出目录，四卡脚本读取同一目录的 SID，训练记录放在其下的 `tiger/seed-42/`。将权重设为零可以复跑原始目标。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
"$GRIS_PYTHON" -m unittest -v test_prefix_mi
"$GRIS_PYTHON" main.py --device cuda:1 --mi-weight 0.05 --output-dir outputs/Beauty/repeat
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_tiger.sh outputs/Beauty/repeat
```

[四卡启动脚本](train_tiger.sh) 调用原项目的 [TIGER 训练器](../DeSE-SID/train_tiger.py)，以上一次 DeSE-SID T5 四卡训练为参照，校验网络参数、样本量及验证用户。T5 为 4 层编码器、4 层解码器、隐藏维度 128、前馈维度 1024、6 个注意力头，全局训练和评估批量分别为 512 和 32。训练采用 FP32、AdamW、学习率 0.0003、10,000 步预热、余弦调度、束宽 20。每轮在固定的 4,473 位用户上验证，最多 150 轮，验证 NDCG@10 连续 20 轮无提升时早停，用最佳权重评估 22,363 位测试用户。

## 码本结果

600 轮训练后，12,101 件商品的五位 SID 全部唯一，含 33 件按文本路由的冷商品。实际宽度为 `[6, 36, 216, 1223, 39]`。TIGER 按原训练器的规则将第五位补到 54 个位置。与上次的 `[6, 36, 216, 1222, 55]` 相比，第四位多一个位置、第五位少一个位置，总词表 3,537，参数量 4,912,384。

下表从实际导出的硬前缀和训练有向转移重新统计 $I(X; Z_{1:l})$，单位为 bit。软分配统计见训练记录的 `levels` 字段。

| 码本 | 第一级 | 第二级 | 第三级 | 第四级 |
|---|---:|---:|---:|---:|
| DeSE-SID | 1.0161 | 2.4273 | 4.2013 | 6.1183 |
| DeSE-SID-MI | 1.0276 | 2.4282 | 4.1591 | 6.0893 |

[商品 SID](outputs/Beauty/seed-42/Beauty.sem_ids) · [训练记录](outputs/Beauty/seed-42/training.json) · [码本统计](outputs/Beauty/seed-42/sid_stats.json) · [TIGER 实际配置](outputs/Beauty/seed-42/tiger/seed-42/effective-config.json) · [验证曲线](outputs/Beauty/seed-42/tiger/seed-42/validation-curve.json)

## 四卡 TIGER 结果

两组均采用种子 42、四张 GTX 1080 Ti 和 NCCL DDP。逐一核对了商品顺序、用户序列、文本向量、验证用户、测试用户和测试目标。两组网络的层数、维度、总词表、参数量及优化设置相同。每轮包含 131,413 个训练样本和 257 次更新。新模型累计更新 16,962 次，加载第 46 轮权重得到下表的测试结果。

| 码本 | 最佳轮次 | 停止轮次 | 验证 NDCG@10 | 测试 Recall@5 | 测试 Recall@10 | 测试 NDCG@5 | 测试 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeSE-SID | 59 | 79 | 5.2706% | 4.6148% | 7.5035% | 2.8969% | 3.8270% |
| DeSE-SID-MI | 46 | 66 | 5.3724% | 4.4985% | 7.3872% | 2.8399% | 3.7630% |

在这次单种子实验中，最佳验证 NDCG@10 提高 0.1018 个百分点。测试集 Top 10 命中的用户从 1,678 人降到 1,652 人，Recall@10 下降 0.1163 个百分点，NDCG@10 下降 0.0641 个百分点。用两组各 223,630 个候选序列重新计算的四项指标均与评估器一致。原有生成流程允许组合出目录外的 SID，基线有 112 个此类候选，新模型有 92 个，评估时均按未命中计。

[最佳 T5 权重](outputs/Beauty/seed-42/tiger/seed-42/checkpoints/best.pth) · [测试指标](outputs/Beauty/seed-42/tiger/seed-42/metrics.json) · [逐用户预测](outputs/Beauty/seed-42/tiger/seed-42/test-predictions.npz) · [原四卡结果](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/command-result.json)
