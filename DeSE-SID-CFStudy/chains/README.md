# Beauty 的同父簇协同链码本

本实验把末位的共享规则从单个四位桶扩到同一个三级父簇。令商品 $i$ 的四位桶为 $b(i)$，第五位为 $k(i)$。在训练相邻转移中，尽量让经常出现的 $x\to y$ 满足 $b(x)=b(y)$ 且 $k(y)=k(x)-1$。T5 或 GRU 可以在多个桶中学习同一个相对位置规则。两种新码本都固定前三位、每个四位桶容量、完整五位码集合与 33 件冷商品的完整 SID。训练图只用 Beauty 留二切分的 131,413 次相邻转移。[导出与约束核验](build.py) · [码本和训练记录](outputs/Beauty/design.json)

## 两种优化

**直接装链**（pack）先在同一三级父簇的暖商品上按训练有向边权从高到低拼链。每个商品至多一个前驱、一个后继，禁止成环。按照链内总权重选择放入连续的空槽位。长链优先截取当前能放入的最长窗口，同长度时取内部边权和最大的片段。分配到能容纳它且保留最多原桶成员的四位桶，并继续分配未占用的子链。其余商品尽量留在原槽位或原桶。固定种子 42 决定训练边并列与剩余项次序。链内正向移动映射为末位减一，方向取自同一研究中的 reverse 对照。[固定四位的对照](../roles/README.md)

**结构熵约束**（joint）从同一 reverse 链分配开始，先在每个原桶恢复冷商品的原末位。令 $F_{xy}$ 为训练相邻次数，$W=F+F^\mathsf{T}$，$N=\sum_{xy}F_{xy}$，$T_0$ 为原硬结构熵树。对于一个固定前三位的槽位置换 $s$，优化

$$
\mathcal L(s)=H^{T_s}(W)-\frac{2}{N}\sum_{x,y}F_{xy}\mathbf 1\{b_s(x)=b_s(y),\ k_s(y)=k_s(x)-1\},
\qquad H^{T_s}(W)\le H^{T_0}(W).
$$

每轮在同一三级父簇内提出两类完整槽位交换。一类对每件暖商品均匀抽八个暖伙伴，另一类尝试把每条父簇内训练边的两个端点分别放到对方的相邻槽位。固定五轮，只接受目标下降且满足硬熵上限的交换。局部得分计算涉及交换位置前后的邻接槽位和两个受影响桶，逐轮独立重算完整目标。该约束固定的是训练图上的熵上限，局部搜索仍可能牺牲部分链边以降低熵。[交换与完整目标](build.py)

## 规则覆盖

覆盖率的分母为同一切分或分组的全部相邻查询。四位桶变化按商品计数。跨日且训练双向均未见的分组共有 11,653 名测试用户，其构造使用真实目标商品，只用于事后诊断。

| 码本 | 四位桶变动商品 | 硬熵（bit） | 训练同桶 | 训练命中减一 | 验证命中减一 | 测试命中减一 | 测试跨日且双向未见的命中数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SE | 0 | 9.395084 | 17.47% | 1.582% | 0.769% | 0.626% | 16 |
| reverse | 0 | 9.395084 | 17.47% | 8.360% | 2.598% | 2.146% | 7 |
| pack | 3,719 | 9.461910 | 15.63% | 9.193% | 2.822% | 2.419% | 4 |
| joint | 1,250 | 9.387274 | 17.76% | 8.488% | 2.652% | 2.249% | 6 |

测试同日组中，reverse、pack、joint 的规则覆盖为 4.033%、4.517%、4.239%。跨日组分别为 0.696%、0.807%、0.720%。Beauty 的同日记录按 ASIN 排列，覆盖差异对这种记录规则敏感。方向容易复用的查询主要集中在训练已见的商品对。[分组原始计数](outputs/Beauty/design.json) · [日期顺序](../direction.md)

## SID-GRU 探针

每个码本以种子 42、43、44 重新训练同一 64 维 GRU。模型仅接收最近 20 件商品的 SID，按四位桶概率与桶内末位概率在全目录为商品排序，屏蔽已看历史。验证与测试各有 22,363 位用户。桶 Top-20 根据第四位全局输出计算，桶内 Top-1 给定真实桶。表中为固定三个种子的均值。[探针及训练协议](../prefix/probe.md) · [逐种子指标](outputs/Beauty/probe/metrics.json)

| 码本 | 验证 NDCG@10 | 测试 NDCG@10 | 测试桶 Top-20 | 测试桶内 Top-1 |
| --- | ---: | ---: | ---: | ---: |
| SE | 5.4841% | 4.1250% | 29.5533% | 21.9291% |
| reverse | 5.7750% | 4.4836% | 29.2239% | 21.1600% |
| pack | 5.4685% | 4.1389% | 29.7008% | 19.5487% |
| joint | 5.8668% | 4.5209% | 29.2611% | 20.9975% |

按验证集 NDCG@10 选择 joint。它比 reverse 高 0.0919 个百分点，用户配对 95% 区间为 [0.0175, 0.1663]。测试两者差值为 +0.0373 个百分点，区间 [−0.0341, +0.1087]。joint 相对硬 SE 的测试增益为 +0.3959 个百分点，区间 [0.2893, 0.5024]。其中同日组贡献 +0.3376 个百分点，跨日组贡献 +0.0583 个百分点。跨日组的组内差值为 +0.1031 个百分点，区间 [−0.0171, +0.2232]。区间先按用户平均三个固定种子上的差值，再作正态近似。码本生成使用一个种子并且依赖同一 Beauty 留二切分。[配对复算](report.py) · [分组和种子区间](outputs/Beauty/paired.json)

pack 的训练与测试规则覆盖最高，测试 NDCG@10 比 reverse 低 0.3447 个百分点，区间 [−0.4652, −0.2242]。它在测试四位桶的全局前 20 覆盖增加 0.4770 个百分点，给定真桶的首位命中减少 1.6113 个百分点。joint 也提高整体 NDCG，但这两项条件指标仍低于硬 SE。单一方向规则的覆盖和给定桶的首位命中是不同目标。训练 T5 时可读取导出的五位码本。[joint 码本](outputs/Beauty/joint/Beauty.sem_ids) · [pack 码本](outputs/Beauty/pack/Beauty.sem_ids)

## 复现

从 DeSE-SID-CFStudy 目录运行。使用已有 Beauty 缓存、硬 SE 和 reverse 归档。两套码本自动导出训练器使用的 `Beauty.sem_ids`、`sid_stats.json` 和 `training.json`。

~~~bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
out=chains/outputs/Beauty
"$GRIS_PYTHON" -B chains/build.py --output "$out"
"$GRIS_PYTHON" -B prefix/probe.py --device cpu --reference se --output "$out/probe" \
  --codebook se=prefix/outputs/Beauty/se --codebook reverse=roles/outputs/Beauty/reverse \
  --codebook "pack=$out/pack" --codebook "joint=$out/joint"
"$GRIS_PYTHON" -B chains/report.py --input "$out"
~~~

另用独立目录重跑生成，两套 Beauty.sem_ids 逐字节一致。导出校验覆盖 12,101 件商品、五位唯一性、固定前三位、整套合法前缀与末位组合和冷商品位置。[生成校验值](outputs/Beauty/design.json)
