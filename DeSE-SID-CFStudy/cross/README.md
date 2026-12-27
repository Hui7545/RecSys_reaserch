# Beauty 固定分桶的跨桶协同码本

硬 SE 将商品按四位前缀分桶，第五位在每个桶内唯一。Beauty 的 131,413 次训练相邻转移中，108,450 次（82.53%）跨四位桶，其中 92,293 次跨第三级父簇。跨日训练转移有 74,392 次，其中 64,556 次（86.78%）跨四位桶。对每个源商品只取出现次数最多的一个跨桶目标，至多覆盖 14,814 次（13.66%）跨桶转移。即使给定真实目标桶，为每个源商品与目标桶只保留一个目标，也只能覆盖 88.41%。因此将方向约束推广为可给多个目标桶、多个末位同时分配概率的共享模型。[训练切分](../../DeSE-SID-Rank/beauty_data.py) · [原有同桶链](../roles/README.md) · [本次训练图统计](outputs/Beauty/design.json)

## 跨桶预测目标

商品 $i$ 的固定四位桶为 $b_i$，第五位为 $k_i$，桶 $b$ 的合法末位为 $0,\ldots,n_b-1$。只在逐用户留二后的训练段计数。对于有向跨桶边，给跨日记录权重 1，同日记录权重 0.5，得到聚合边权 $w_{xy}$。Beauty 的同日记录含 ASIN 排序。本次权重、秩和训练预算在探针结果产生前固定。[日内顺序核验](../direction.md) · [实现与参数](build.py)

记源桶、目标桶转移计数为 $C_{ab}=\sum_{x:b_x=a,y:b_y=b}w_{xy}$。对 $b\ne a$，将桶对计数向平滑后的训练目标桶热度 $\pi_a(b)\propto 1+\sum_c C_{cb}$ 收缩，得到 $p_0(b\mid a)=(C_{ab}+50\pi_a(b))/(50+\sum_c C_{ac})$。$\pi_a$ 在所有异桶上归一，源桶的概率为零。

令 $u_k$ 为源末位向量，$v_b$ 为目标桶向量，$t_j$ 为目标末位向量，$\beta_j$ 为目标末位偏置。源、目标向量独立参数化以表达方向。向量维度为 4，最多 46 个源角色在 1,222 个源桶间复用。同一个源末位可以对多个目标桶和目标末位赋予高分。

$$
q_B(b\mid a,k)=\frac{p_0(b\mid a)e^{u_k^\top v_b}}
                       {\sum_{c\ne a}p_0(c\mid a)e^{u_k^\top v_c}},\qquad b\ne a,
$$

$$
q_K(j\mid b,k)=\frac{e^{\beta_j+u_k^\top t_j}}
                       {\sum_{\ell=0}^{n_b-1}e^{\beta_\ell+u_k^\top t_\ell}},\qquad 0\le j<n_b.
$$

码本优化目标是异桶商品条件概率的负对数似然，加上参数 $\theta=(u,v,t,\beta)$ 的平方惩罚。桶项在整个异桶目录归一，叶子项给定桶后在合法末位中归一。

$$
\ell(x,y)=-\log q_B(b_y\mid b_x,k_x)-\log q_K(k_y\mid b_y,k_x),\qquad
\mathcal L(k,\theta)=\frac{\sum_{x,y}w_{xy}\,\ell(x,y)}{\sum_{x,y}w_{xy}}
                      +\frac{0.0003}{2}\lVert\theta\rVert_2^2.
$$

给定所有末位，用 L-BFGS 拟合读出参数。固定读出参数和其他桶的映射，待更新桶的每条训练边最多只有一个端点属于该桶。商品 $i$ 分到槽 $r$ 的代价可以独立累加。

$$
A_b(i,r)=\sum_{y:b_y\ne b}w_{iy}\,\ell(i,y;k_i=r)
          +\sum_{x:b_x\ne b}w_{xi}\,\ell(x,i;k_i=r).
$$

在该桶可用槽位上求线性分配，精确最小化这一步的总代价。对所有桶轮流更新，共四轮，最后拟合一次读出器以核算目标，最终只导出商品到五位 SID 的映射。归一项通过按源桶、末位和桶容量累计充分统计计算。代码逐轮直接复算目标并检查分配前后差值与线性分配的增量一致。[目标与求解器](build.py)

## 四套新码本和三套归档基线

四套从归档 reverse 的桶内末位起步，并恢复 33 件训练图零度商品的原 SE 末位。将 reverse 中同桶且满足 $k_y=k_x-1$、在训练中出现至少两次的有向边定义为强边。恢复冷商品槽位后，1,382 条强边中仍有 1,372 条的两个末位保留原样，将这 1,372 条边的端点固定在对应槽位。它们覆盖 6,576 次训练转移，占原 reverse 强边出现次数的 99.55%。固定 2,220 个槽位含冷商品。unprotected 保留冷商品槽位，其余槽位均可分配。[保护约束](build.py) · [固定槽位核验](outputs/Beauty/design.json)

| 码本 | 源与目标 | 可分配槽位 |
| --- | --- | --- |
| protected | 原训练跨桶边，秩 4 | 固定强边端点及冷商品 |
| unprotected | 原训练跨桶边，秩 4 | 固定冷商品 |
| rewired | 按各自原桶与日期标记独立置换源、目标端点，秩 4 | 固定强边端点及冷商品 |
| source_blind | 原训练跨桶边，秩 0，桶项只读源桶，叶项只用共享目标末位偏置 | 固定强边端点及冷商品 |

置换保持每个桶对的同日与跨日事件数，以及每件商品在两个日期分组中的入边、出边出现次数。真实与置换边的加权重叠为 9.92%，4.46% 的原始事件保留两个端点。四组均保有 12,101 个可唯一解码的五位 SID，词表宽度 6、36、216、1,222、46。每件商品的前四位与硬 SE 相同，所有原始合法槽位及每桶容量逐项相同，在原训练图上的硬熵均为 9.395084 bit。给定真实桶时，末位与商品双射，所以无限容量条件模型的最优末位 NLL 与置换无关。这里检验有限容量共享模型对跨桶关系的可预测性。[置换与码本核验](outputs/Beauty/design.json) · [码本导出](build.py)

CPU 探针复用三套已完成的基线 se、reverse 和 joint。joint 允许在同一个第三级父簇内交换四位桶，仍保留全部原合法槽位。本次四套新码本都从头训练相同的 64 维 SID-GRU，种子为 42、43、44，每个训练五轮、更新参数 1,300 步。评估在过滤最近最多 20 件已看商品的全目录上排名。跨桶、同桶和训练双向未见的分组都用固定的硬 SE 码本与训练图计算。查询的日期标记使用最后一件历史商品与真值的日期，仅用于事后分组。探针只接收历史 SID。[探针协议](../prefix/probe.md) · [同父簇链实验](../chains/README.md) · [分组与配对校验](report.py)

## SID-GRU 结果

下表是三个固定种子的平均 NDCG@10。跨日且双向未见表示最后一件历史商品与目标的相邻转移，在训练段的两个方向均未出现。各子组仍在完整目录排名。[逐种子指标](outputs/Beauty/probe/metrics.json) · [逐用户配对与分组](outputs/Beauty/paired.json)

| 码本 | 验证全量 | 测试全量 | 测试跨桶 | 测试跨日且双向未见 | 测试跨桶、跨日且双向未见 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 查询数 | 22,363 | 22,363 | 20,838 | 11,653 | 11,454 |
| se | 5.4841% | 4.1250% | 2.0679% | 1.3882% | 1.0552% |
| reverse | 5.7750% | 4.4836% | 2.0665% | 1.3100% | 1.0235% |
| joint | 5.8668% | 4.5209% | 2.1245% | 1.2904% | 1.0088% |
| protected | 5.6232% | 4.3367% | 2.0381% | 1.3402% | 0.9973% |
| unprotected | 5.4281% | 4.1673% | 2.1214% | 1.3738% | 1.0493% |
| rewired | 5.6414% | 4.3611% | 2.0931% | 1.3911% | 1.0441% |
| source_blind | 5.6880% | 4.4118% | 2.1395% | 1.3745% | 1.0370% |

每个用户的三个种子求平均后配对计算 95% 正态近似区间。下表的差值与区间单位为百分点。区间反映固定码本和固定模型种子下的用户波动，未做多重比较校正。[逐用户配对与分组](outputs/Beauty/paired.json)

| protected 相对 | 验证全量 | 测试全量 | 测试跨桶、跨日且双向未见 |
| --- | ---: | ---: | ---: |
| se | +0.1391 [0.0371, 0.2411] | +0.2117 [0.1176, 0.3058] | −0.0579 [−0.1375, 0.0216] |
| reverse | −0.1517 [−0.2464, −0.0570] | −0.1469 [−0.2288, −0.0649] | −0.0262 [−0.0988, 0.0464] |
| unprotected | +0.1951 [0.0901, 0.3000] | +0.1694 [0.0761, 0.2628] | −0.0520 [−0.1317, 0.0276] |
| rewired | −0.0182 [−0.0961, 0.0597] | −0.0244 [−0.0969, 0.0481] | −0.0468 [−0.1124, 0.0189] |
| source_blind | −0.0647 [−0.1467, 0.0173] | −0.0751 [−0.1480, −0.0022] | −0.0397 [−0.1079, 0.0284] |

protected 相对硬 SE 的测试增量中，1,525 条同桶查询贡献 +0.2395 个百分点，20,838 条跨桶查询贡献 −0.0278 个百分点。测试跨桶、跨日且双向未见时，正确桶 Top-20 从 19.54% 降到 19.09%，给定正确桶的叶子 Top-1 从 22.49% 降到 22.00%。进一步筛选最近 20 件商品均无训练相邻边的 9,996 条跨桶、跨日测试查询，protected 相对 SE 的 NDCG@10 差值是 −0.0270 个百分点 [−0.0903, 0.0362]。[全目录与条件指标](outputs/Beauty/paired.json)

原 reverse 有 10,986 次训练同桶转移满足末位减一，protected 保留或重新形成 7,486 次，unprotected 有 2,427 次。硬 SE 的覆盖为 2,079 次。保护强边改善整体排名，但平均验证分低于只做同桶链的 reverse。四套新码本中 source_blind 的验证均值最高，完整七组中仍是原先的 joint 最高。[同桶规则覆盖](outputs/Beauty/design.json) · [原链覆盖](../chains/outputs/Beauty/design.json)

## 固定码本的真实转移读出诊断

固定分桶的六套码本各自统一用真实训练边拟合同一套秩 4 和秩 0 读出器。两组使用相同种子和五次拟合预算。诊断以历史末件的 SID 为输入，条件是已知目标在源桶之外，桶项在所有异桶中归一，叶项在真实目标桶的全体合法商品中归一。它测量条件概率，无需完整历史或 T5。以下 NLL 单位为 bit，差值为同一码本上秩 4 减秩 0，正值代表读入源末位带来更大的误差。[固定码本诊断](diagnose.py) · [分组和区间](outputs/Beauty/reader.json)

| 码本 | 验证跨桶、跨日未见联合 NLL 差 | 测试跨桶、跨日未见联合 NLL 差 [95% 区间] |
| --- | ---: | ---: |
| se | −0.01136 | −0.01205 [−0.01640, −0.00770] |
| reverse | −0.01414 | −0.01239 [−0.01640, −0.00838] |
| protected | +0.03873 | +0.05114 [0.04246, 0.05982] |
| unprotected | +0.06319 | +0.06504 [0.05488, 0.07520] |
| rewired | −0.01588 | −0.01303 [−0.01705, −0.00901] |
| source_blind | −0.01544 | −0.01541 [−0.01939, −0.01144] |

protected 的秩 4 读出器在真实训练图上的联合 NLL 从秩 0 的 6.67836 降到 6.61006 nats。到跨桶、跨日且双向未见的测试组，桶 NLL 增加 0.02034 bit，真桶叶子 NLL 增加 0.03080 bit。固定秩 4 读出器时，protected 的联合 NLL 也比 rewired 高 0.06375 bit [0.05179, 0.07571]。这支持对训练商品对过拟合的解释。两项测试条件都不排除经更长历史或间接邻接可见的信号，无法等同无交互商品。当前证据来自 Beauty 一次逐用户留二、一次码本初始化、一个秩和同日权重设置，以及 CPU 探针。[诊断原始数据](outputs/Beauty/reader.json)

## 复现

从 Graph-rec-sid 根目录运行。码本拟合、探针和统计顺序执行，最多四个 CPU 计算线程。

~~~bash
source ../RecModel-Analysis/paper/GrIS/reproduce/env.sh
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
study_dir=DeSE-SID-CFStudy
cross_dir="$study_dir/cross/outputs/Beauty"

"$GRIS_PYTHON" -B "$study_dir/cross/build.py"
"$GRIS_PYTHON" -B "$study_dir/prefix/probe.py" --device cpu --reference se --output "$cross_dir/probe" \
  --codebook "se=$study_dir/prefix/outputs/Beauty/se" --codebook "reverse=$study_dir/roles/outputs/Beauty/reverse" \
  --codebook "joint=$study_dir/chains/outputs/Beauty/joint" --codebook "protected=$cross_dir/protected" \
  --codebook "unprotected=$cross_dir/unprotected" --codebook "rewired=$cross_dir/rewired" \
  --codebook "source_blind=$cross_dir/source_blind"
"$GRIS_PYTHON" -B "$study_dir/cross/report.py"
"$GRIS_PYTHON" -B "$study_dir/cross/diagnose.py"
~~~

已用同一 CPU 配置在独立目录重建四套码本，逐字节复现了 SID 与设计记录。配对报告和固定码本诊断也重算至逐字节一致。[设计记录](outputs/Beauty/design.json) · [配对报告](outputs/Beauty/paired.json) · [读出诊断](outputs/Beauty/reader.json)
