# 改进四 · 逐层加权的前缀结构熵增益

在原始 DeSE-SID 损失上加入 $-0.05\sum_{l=1}^4\beta_l G_l$，从粗到细的权重为 $(1,0.75,0.5,0.25)$。$G_l$ 累加第 $l$ 级所有完整前缀的簇内体积占比乘以父子体积比的对数。

设 $s_{cp}$ 为簇 $c$ 到父簇 $p$ 的软分配概率，$v_c$ 和 $u_c$ 为按增强商品图总体积归一化的簇体积与簇内体积。两端节点沿相同祖先路径的概率由 $r_{root}=1$、$r_c=\sum_p s_{cp}^2r_p$ 递推。于是

$$
G_l=\sum_{c,p} u_c r_p s_{cp}^2\log_2\frac{v_p}{s_{cp}v_c}.
$$

这一步复用原结构熵的簇统计量。每条边两端需要同时进入同一前缀，因此使用分配概率的平方。代码对零概率项作数值保护。小图测试覆盖软路径枚举、梯度、整体权重缩放和硬分配极限。终温推理的四级软前缀增益为 1.2085、0.7203、0.4743、0.2638 bit。

## 实验设置与码本

以 [DeSE-SID 原四卡实验](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/effective-config.json) 为对照。使用 Beauty 5-core 用户序列，每人倒数第二件商品用于验证、最后一件用于测试。131,413 次训练转移、冻结的 768 维 Sentence-T5-base 向量、种子 42 与 600 轮码本训练设置均沿用原实验。四级聚类后按商品号增加消歧位，33 件冷商品按文本逐层路由。

五位实际容量为 `[6, 36, 216, 1221, 41]`，12,101 件商品均获得唯一 SID。按固定的训练转移计数图评估，硬树结构熵为 9.6408 bit，前四位一致的训练转移占 15.57%。下游训练将第五位补到 56 个位置，T5 总词表为 3,537，训练参数为 4,912,384。

[实现](main.py) · [公共码本训练入口](../DeSE-SID/experiment.py) · [训练记录](outputs/Beauty/seed-42/training.json) · [商品 SID](outputs/Beauty/seed-42/Beauty.sem_ids) · [码本统计](outputs/Beauty/seed-42/sid_stats.json)

## 复现

在本目录使用上次的 GrIS 环境和缓存。复跑使用新的输出目录。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
"$GRIS_PYTHON" -m unittest discover -v
"$GRIS_PYTHON" main.py --device cuda:0 --gain-weight 0.05 --depth-weights 1 0.75 0.5 0.25 --output-dir outputs/Beauty/repeat
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_tiger.sh outputs/Beauty/repeat
```

[四卡启动脚本](train_tiger.sh) 调用[原版训练器](../DeSE-SID/train_tiger.py)。TIGER 使用 4 层编码器、4 层解码器、隐藏维度 128、前馈维度 1024、6 个注意力头和束宽 20。采用 FP32、AdamW、学习率 0.0003、预热 10,000 步、余弦调度，全局训练和评估批量分别为 512 和 32。每轮 257 步，固定 4,473 名验证用户，按 NDCG@10 选取模型，连续 20 轮无提升早停，上限 150 轮。

## 四卡 TIGER 结果

两组均用种子 42，验证指标为最佳轮次的 NDCG@10。使用相同的 22,363 名测试用户和目标商品，从每位用户的 10 条候选 SID 复算四项测试指标，结果与训练器一致。

| 码本 | 最佳轮次 | 停止轮次 | 验证 NDCG@10 | 测试 Recall@5 | 测试 Recall@10 | 测试 NDCG@5 | 测试 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 DeSE-SID | 59 | 79 | 5.2706% | 4.6148% | 7.5035% | 2.8969% | 3.8270% |
| 加权增益 | 66 | 86 | 5.3977% | 4.4493% | 7.5750% | 2.8665% | 3.8728% |

与基线相比，测试 Recall@10 提高 0.0715 个百分点，NDCG@10 提高 0.0458 个百分点。Recall@5 下降 0.1655 个百分点，NDCG@5 下降 0.0304 个百分点。最终 10 条候选中的目标前缀覆盖率由粗到细依次为 68.4345%、45.5485%、29.7411%、16.9119%。完整五位命中 1,694 人，基线为 1,678 人。

[四卡配置](outputs/Beauty/seed-42/tiger/seed-42/effective-config.json) · [验证曲线](outputs/Beauty/seed-42/tiger/seed-42/validation-curve.json) · [最佳模型](outputs/Beauty/seed-42/tiger/seed-42/checkpoints/best.pth) · [测试指标](outputs/Beauty/seed-42/tiger/seed-42/metrics.json) · [逐用户预测](outputs/Beauty/seed-42/tiger/seed-42/test-predictions.npz)
