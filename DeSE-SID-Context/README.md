# 改进二 · 多关系结构熵与共同上下文

训练段有向计数矩阵 $T$ 以行表示上一件商品、列表示下一件商品。共同上下文图为

$$
W_{ctx}=T^\top D_{out}^{-1}T,\qquad D_{out}=\operatorname{diag}(T\mathbf{1}).
$$

零出度行的逆权重为零，去掉生成的自环。训练段有 114,582 种有向转移，构成 1,190,910 条不同的无向上下文边。12,068 个训练图节点中有 35 个在这张关系图上孤立，仍参与另外两张图的计算。

同一组软分配分别用于当轮 SLL 文本近邻图、去自环的 $T+T^\top$、共同上下文图。三张图独立计算体积、割边和归一化，结构熵损失为 $0.2H_{sem}+0.5H_{trans}+0.3H_{ctx}$。该项再乘原实验的结构熵系数 0.2。终温推理的三个软结构熵分别为 8.4710、9.7592、10.8290 bit。

导出时按父前缀和本层标签联合编号。第三层的 216 个硬标签中有 2 个跨父节点，因此导出 218 个前缀。第四层 1,221 个硬标签得到 1,225 个前缀。

## 实验设置与码本

以 [DeSE-SID 原四卡实验](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/effective-config.json) 为对照。使用 Beauty 5-core 用户序列，每人倒数第二件商品用于验证、最后一件用于测试。131,413 次训练转移、冻结的 768 维 Sentence-T5-base 向量、种子 42 与 600 轮码本训练设置均沿用原实验。四级聚类后按商品号增加消歧位，33 件冷商品按文本逐层路由。

五位实际容量为 `[6, 36, 218, 1225, 39]`，12,101 件商品均获得唯一 SID。按固定的训练转移计数图评估，硬树结构熵为 9.7586 bit，前四位一致的训练转移占 14.70%。下游训练将第五位补到 50 个位置，T5 总词表为 3,537，训练参数为 4,912,384。

[实现](main.py) · [公共码本训练入口](../DeSE-SID/experiment.py) · [训练记录](outputs/Beauty/seed-42/training.json) · [商品 SID](outputs/Beauty/seed-42/Beauty.sem_ids) · [码本统计](outputs/Beauty/seed-42/sid_stats.json)

## 复现

在本目录使用上次的 GrIS 环境和缓存。复跑使用新的输出目录。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
"$GRIS_PYTHON" -m unittest discover -v
"$GRIS_PYTHON" main.py --device cuda:0 --weights 0.2 0.5 0.3 --output-dir outputs/Beauty/repeat
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_tiger.sh outputs/Beauty/repeat
```

[四卡启动脚本](train_tiger.sh) 调用[原版训练器](../DeSE-SID/train_tiger.py)。TIGER 使用 4 层编码器、4 层解码器、隐藏维度 128、前馈维度 1024、6 个注意力头和束宽 20。采用 FP32、AdamW、学习率 0.0003、预热 10,000 步、余弦调度，全局训练和评估批量分别为 512 和 32。每轮 257 步，固定 4,473 名验证用户，按 NDCG@10 选取模型，连续 20 轮无提升早停，上限 150 轮。

## 四卡 TIGER 结果

两组均用种子 42，验证指标为最佳轮次的 NDCG@10。使用相同的 22,363 名测试用户和目标商品，从每位用户的 10 条候选 SID 复算四项测试指标，结果与训练器一致。

| 码本 | 最佳轮次 | 停止轮次 | 验证 NDCG@10 | 测试 Recall@5 | 测试 Recall@10 | 测试 NDCG@5 | 测试 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 DeSE-SID | 59 | 79 | 5.2706% | 4.6148% | 7.5035% | 2.8969% | 3.8270% |
| 三关系熵 | 57 | 77 | 5.2524% | 4.6192% | 7.4140% | 2.9498% | 3.8513% |

与原四卡基线相比，NDCG@10 提高 0.0242 个百分点，Recall@10 下降 0.0894 个百分点。最终 10 条候选中，至少一个候选的第一、二、三、四位前缀与真实商品完全一致的用户比例分别为 68.0901%、45.7720%、29.1016% 和 17.1936%。完整五位命中 1,658 人，基线为 1,678 人。

[四卡配置](outputs/Beauty/seed-42/tiger/seed-42/effective-config.json) · [验证曲线](outputs/Beauty/seed-42/tiger/seed-42/validation-curve.json) · [最佳模型](outputs/Beauty/seed-42/tiger/seed-42/checkpoints/best.pth) · [测试指标](outputs/Beauty/seed-42/tiger/seed-42/metrics.json) · [逐用户预测](outputs/Beauty/seed-42/tiger/seed-42/test-predictions.npz)
