# 改进一 · 流行度校正结构熵

对训练中的相邻商品转移合并方向并去掉自环，得到计数 $T_{ij}$。令 $a_{ij}=\log(1+T_{ij})$，$d_i=\sum_j a_{ij}$，$n_{ij}$ 为支持该无向商品对的独立用户数。只在正边上计算

$$
w_{ij}=\frac{n_{ij}}{n_{ij}+1}\frac{a_{ij}}{(d_i d_j)^{0.25}} .
$$

将 111,649 条协同边的权重缩放至均值 1，再加入原模型权重为 0.4 的语义边。结构熵各层的总量、体积及割边均在这张新图上计算。表示传播、注意力与边重构仍采用原定义。校正后的行为边权范围为 0.2137 到 12.4441。

## 实验设置与码本

以 [DeSE-SID 原四卡实验](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/effective-config.json) 为对照。使用 Beauty 5-core 用户序列，每人倒数第二件商品用于验证、最后一件用于测试。131,413 次训练转移、冻结的 768 维 Sentence-T5-base 向量、种子 42 与 600 轮码本训练设置均沿用原实验。四级聚类后按商品号增加消歧位，33 件冷商品按文本逐层路由。

五位实际容量为 `[6, 36, 216, 1225, 46]`，12,101 件商品均获得唯一 SID。按固定的训练转移计数图评估，硬树结构熵为 9.5871 bit，前四位一致的训练转移占 16.19%。下游训练将第五位补到 52 个位置，T5 总词表为 3,537，训练参数为 4,912,384。

[实现](main.py) · [公共码本训练入口](../DeSE-SID/experiment.py) · [训练记录](outputs/Beauty/seed-42/training.json) · [商品 SID](outputs/Beauty/seed-42/Beauty.sem_ids) · [码本统计](outputs/Beauty/seed-42/sid_stats.json)

## 复现

在本目录使用上次的 GrIS 环境和缓存。复跑使用新的输出目录。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
"$GRIS_PYTHON" -m unittest discover -v
"$GRIS_PYTHON" main.py --device cuda:0 --alpha 0.25 --tau 1 --output-dir outputs/Beauty/repeat
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_tiger.sh outputs/Beauty/repeat
```

[四卡启动脚本](train_tiger.sh) 调用[原版训练器](../DeSE-SID/train_tiger.py)。TIGER 使用 4 层编码器、4 层解码器、隐藏维度 128、前馈维度 1024、6 个注意力头和束宽 20。采用 FP32、AdamW、学习率 0.0003、预热 10,000 步、余弦调度，全局训练和评估批量分别为 512 和 32。每轮 257 步，固定 4,473 名验证用户，按 NDCG@10 选取模型，连续 20 轮无提升早停，上限 150 轮。

## 四卡 TIGER 结果

两组均用种子 42，验证指标为最佳轮次的 NDCG@10。使用相同的 22,363 名测试用户和目标商品，从每位用户的 10 条候选 SID 复算四项测试指标，结果与训练器一致。

| 码本 | 最佳轮次 | 停止轮次 | 验证 NDCG@10 | 测试 Recall@5 | 测试 Recall@10 | 测试 NDCG@5 | 测试 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 DeSE-SID | 59 | 79 | 5.2706% | 4.6148% | 7.5035% | 2.8969% | 3.8270% |
| 流行度校正 | 50 | 70 | 5.1814% | 4.6774% | 7.6466% | 3.0004% | 3.9575% |

按目标商品在训练段的交互次数分组，Top 10 命中用户总数从 1,678 人升至 1,710 人。低频组命中减少 4 人，6 到 20 次组增加 4 人，超过 20 次组增加 32 人。该次实验的整体增量集中在高频组。

| 目标商品训练交互次数 | 测试用户数 | 基线命中人数 | 流行度校正命中人数 |
|---|---:|---:|---:|
| 0 | 138 | 0 | 0 |
| 1 到 5 | 6,059 | 126 | 122 |
| 6 到 20 | 8,328 | 406 | 410 |
| 21 次及以上 | 7,838 | 1,146 | 1,178 |

[四卡配置](outputs/Beauty/seed-42/tiger/seed-42/effective-config.json) · [验证曲线](outputs/Beauty/seed-42/tiger/seed-42/validation-curve.json) · [最佳模型](outputs/Beauty/seed-42/tiger/seed-42/checkpoints/best.pth) · [测试指标](outputs/Beauty/seed-42/tiger/seed-42/metrics.json) · [逐用户预测](outputs/Beauty/seed-42/tiger/seed-42/test-predictions.npz)
