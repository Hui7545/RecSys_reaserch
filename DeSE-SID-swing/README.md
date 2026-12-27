# Beauty 上的两组 Swing 码本实验

以 [balanced_k3](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/training.json) 的 Sentence-T5 码本为基线。两组均使用 Beauty 5-core 的 22,363 名用户和 12,101 件商品。每位用户留出末两项，只用前面的 153,776 次交互计算 Swing。DeSE 复用基线的 768 维文本向量、种子 42、600 轮训练、[1224, 216, 36, 6] 层宽和 3 个语义近邻，语义权重为 0.4。

## 建图与码本

[构图程序](swing_graph.py) 调用 [Swing 原始打分函数](../../RecModel-Analysis/paper/ManCAR/probe.py)，先按有向分数严格筛选，每行按分数降序、商品编号升序取前 30。两个方向取并集并保留较大得分，去除自环。各目录中的 `swing_graph.npz` 存储按原始二值转移图总权重缩放后的 Swing 分量 S，行列为 [Beauty 商品顺序](../DeSE-SID/cache/Beauty/items.json)，从 0 起始。具体缩放系数、分数和图统计见对应 `training.json` 的 `swing_config`。

- **方案三**采用得分大于 0.01 的 Top-30 加权图 S，共 36,169 条无向边。表示传播、结构熵和注意力都使用 S 加上语义补边。 [原始码本](scheme3_k30_alpha0.01/Beauty.sem_ids) · [训练记录](scheme3_k30_alpha0.01/training.json) · [码本统计](scheme3_k30_alpha0.01/sid_stats.json)
- **方案四**采用所有正分数的 Top-30，Swing 分量有 48,081 条无向边，新增 29,764 条。原始转移计数图为 T，二值转移图为 B。表示传播和结构熵使用 B + 0.8 S，注意力使用 T + 0.8 S，各自再加语义补边。融合行为图共 141,413 条无向边。 [训练及下游码本](scheme4_k30_weight0.8/Beauty.sem_ids) · [训练记录](scheme4_k30_weight0.8/training.json) · [码本统计](scheme4_k30_weight0.8/sid_stats.json)

| 码本 | 图内商品 | 文本路由 | 原始五位容量 | 最细层相邻转移保留率 | 簇内文本余弦 | 硬结构熵，bit |
|---|---:|---:|---|---:|---:|---:|
| balanced_k3 | 12,068 | 33 | [6, 36, 216, 1222, 46] | 15.1309% | 0.8878 | 9.6476 |
| 方案三 | 7,262 | 4,839 | [6, 36, 216, 1120, 287] | 17.4633% | 0.8931 | 10.1669 |
| 方案四 | 12,068 | 33 | [6, 36, 216, 1218, 59] | 15.0708% | 0.8892 | 9.6942 |

硬结构熵和转移保留率使用同一张原始训练转移计数图，计入文本路由后的商品标签，转移总数为 131,413。文本余弦按原图中有同簇同伴的商品等权平均。三套五位码本都覆盖全部 12,101 件商品，完整 SID 各自唯一。

## 四卡 TIGER

[方案三的原始容量](scheme3_k30_alpha0.01/sid_stats.json) 合计 1,665，超过基线商品词表 130 个位置。[下游输入转换](pack_tiger.py) 选出最小的 260 个细簇，按不同父前缀配成 130 对，每对共享一个第四位 token。583 件商品使用共享嵌入。将高编号压到空位后，各位容量为 [6, 36, 216, 990, 287]。逐项核验前一至五位对应的商品分组完全一致。方案三多了一项跨父簇的第四位嵌入共享，解读与基线的差异时需同时考虑这一因素。加载权重时请使用下游专用码本。 [方案三下游码本](scheme3_k30_alpha0.01/tiger_input/Beauty.sem_ids) · [编号映射](scheme3_k30_alpha0.01/tiger_input/training.json)

两组使用 [基线 TIGER 配置](../DeSE-SID/outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/effective-config.json) 和同一份真实历史序列。四卡 NCCL DDP、FP32、4 层编码器和 4 层解码器、隐藏维度 128、前馈维度 1024、6 头、总词表 3,537、4,912,384 个可训练参数。AdamW 学习率 0.0003，预热 10,000 步后余弦衰减。全局训练批量 512，评估批量 32，每轮 257 步。固定 4,473 名验证用户，按验证 NDCG@10 选最佳权重，连续 20 轮未提升时早停，最多 150 轮。最终测试覆盖 22,363 名用户，束宽 20，保留前 10 个预测。

## 复现

在本目录使用基线环境，以下命令将结果写入新的目录。四卡启动脚本会自动选择各自的 TIGER 输入。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
"$GRIS_PYTHON" -m unittest discover -v
"$GRIS_PYTHON" main.py --scheme 3 --device cuda:1 --output-dir repeat3
"$GRIS_PYTHON" pack_tiger.py repeat3
bash train_tiger.sh repeat3
"$GRIS_PYTHON" main.py --scheme 4 --device cuda:2 --output-dir repeat4
bash train_tiger.sh repeat4
```
