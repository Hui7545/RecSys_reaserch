# DeSE-SID · Beauty 自底向上聚合

种子 42 下，Sentence-T5-base 生成的实际码本为 `[6, 36, 216, 1222, 46]`，Qwen3-Embedding-0.6B 为 `[6, 36, 216, 1219, 51]`。前四个数是分层前缀数，第五个数是同一最细前缀下的最大商品数。两套码本各覆盖 12,101 件商品，五位编码均唯一。

| 编码器 | 商品 SID | 码本统计 | 训练与逐层诊断 | 聚类标签 |
|---|---|---|---|---|
| T5 | [Beauty.sem_ids](outputs/Beauty/bottom_up/balanced_k3/Beauty.sem_ids) | [统计](outputs/Beauty/bottom_up/balanced_k3/sid_stats.json) | [训练](outputs/Beauty/bottom_up/balanced_k3/training.json) | [标签](outputs/Beauty/bottom_up/balanced_k3/graph_hierarchy_labels.json) |
| Qwen | [Beauty.sem_ids](outputs/Beauty/bottom_up/balanced_k3/qwen/Beauty.sem_ids) | [统计](outputs/Beauty/bottom_up/balanced_k3/qwen/sid_stats.json) | [训练](outputs/Beauty/bottom_up/balanced_k3/qwen/training.json) | [标签](outputs/Beauty/bottom_up/balanced_k3/qwen/graph_hierarchy_labels.json) |

## 为什么从局部分裂改为自底向上聚合

旧版沿用了 RecDMoN 的递归方式，以便直接得到每个父簇最多六个子簇的四位前缀。它先把全图分成六组，再在各父簇的子图上单独训练并硬分裂，额外处理均衡和空分支。父簇一旦确定，下一层只看其内部节点。旧版训练记录中每个 `splits` 条目对应一次局部求解。 [RecDMoN 递归实现](../graph-informed-sids/gensid/hierarchical_mincut_clustering.py) · [旧版记录](outputs/Beauty/training.json)

DeSE 论文第 4.3 节、附录 B 的 Algorithm 1 和官方 `ASS.forward` 从商品节点往根聚合。当前实现把四个 ASS 堆在一张图上，每轮用全树软结构熵与边重构损失共同反传。聚合方向为细到粗，导出方向为粗到细。当前版沿用论文式 (12) 的聚合和累计分配解码。为解决 Beauty 上的坍塌，式 (11) 的分配分支改用邻居加权注意力和余弦原型，并加入残差与两项训练正则。 [DeSE 论文](../2505.14040.pdf) · [官方模型](../DeSE/model.py) · [GrIS 论文](../2610.01533.pdf) · [生成入口](main.py)

## 坍塌定位

早期自底向上版本采用 `K=1` 和论文式 (11) 的全行有符号归一化，T5 和 Qwen 的码本分别为 `[1,1,1,155,4077]` 和 `[1,1,1,285,2615]`。改到 `K=3` 并在邻居内按转移次数联合归一化后，细簇增加到 935 和 946，前三位仍为常数。 [初版 T5](outputs/Beauty/bottom_up/training.json) · [初版 Qwen](outputs/Beauty/bottom_up/qwen/training.json) · [K=3 T5](outputs/Beauty/bottom_up/weighted_k3/training.json) · [K=3 Qwen](outputs/Beauty/bottom_up/weighted_k3/qwen/training.json)

对修复前的 `K=3` 模型进行最终推理时，记录了各层 `ASS.assignment` 的线性输出。两组在第 2、3、4 个 ASS 的最大分数均为负，经过 ReLU 后整行变为零。softmax 给每个候选簇相同概率，12,068 个图节点对应的累计分配也逐行完全并列，`argmax` 统一取第 0 列。这个现象发生在导出前。

| ASS 层，细→粗 | 输出簇数 | T5 的 ReLU 前最大值 | Qwen 的 ReLU 前最大值 | 两组各自整行非正的行数 |
|---|---:|---:|---:|---:|
| 1 | 1,296 | 1.139349 | 1.328755 | 0 / 12,068 |
| 2 | 216 | −0.001549 | −0.000390 | 1,296 / 1,296 |
| 3 | 36 | −0.024837 | −0.002525 | 216 / 216 |
| 4 | 6 | −0.714616 | −0.059259 | 36 / 36 |

## 实施细节

### 训练数据与层宽

沿用 GrIS 的 Amazon Reviews 2014 Beauty 5-core 商品编号和按用户留出最后两次交互的划分。每人最后一次用于测试，倒数第二次用于验证。只从 `sequence[:-2]` 提取相邻商品对，合并方向、累计次数、去掉自环。22,363 位用户产生 131,413 次训练转移和 111,649 条去重无向边。记训练转移次数矩阵为 $T_0$，二值行为图为 $A_{g,0}=\mathbf{1}[T_0>0]$，额外重复次数为 $R_0=T_0-A_{g,0}$，合计 19,764 次。 [数据处理](beauty.py) · [图构建](hierarchy.py)

冻结 GrIS 使用的 Sentence-T5-base 768 维或 Qwen3-Embedding-0.6B 1024 维商品文本向量。仅用 12,068 个有训练边的商品估计中心，减均值后逐行 L2 归一化并乘 $\sqrt{d_{in}}$。33 个冷商品在最终推理后按文本路由。

| 聚合顺序 | 输入节点数 | 分配列数 | 相邻分配矩阵 | 对应 SID 位置 |
|---|---:|---:|---|---:|
| 商品 → 细簇 | 12,068 | 1,224 | $S_1$ | 4 |
| 细簇 → 中细簇 | 1,224 | 216 | $S_2$ | 3 |
| 中细簇 → 中粗簇 | 216 | 36 | $S_3$ | 2 |
| 中粗簇 → 粗簇 | 36 | 6 | $S_4$ | 1 |
| 粗簇 → 根 | 6 | 1 | 全 1 列 | 仅计算熵 |

为接近 GrIS 在 Beauty 上约 1,220 个有效细簇的规模，两组共用 1,224 个候选细簇。其余三级沿用 $6^3,6^2,6$ 的预算。层宽是全图每层可选择的列数，每个父簇的子簇数量、实际占用和叶桶大小由分配决定。原始 $6^4=1296$ 预算的独立对照见下表。 [GrIS 配置](../graph-informed-sids/scripts/run_recdmon.sh) · [默认参数](hierarchy.py)

### SLL 和邻居注意力

1. 在每个 ASS 的输入上单独建立属性图。两层 MLP 投影后，按欧氏距离选 `min(3, N−1)` 个其他节点，生成有向二值矩阵 $B$。对称化 $A_f=(B+B^\top)/2$ 后，每个节点的邻居数可能超过 3。单向选择和双向互选的权重分别为 0.5 和 1。官方 `KNN` 查询候选时包含自身，当前版为补充三个邻居而排除自身。沿用官方离散 KNN 的梯度边界，MLP 只按种子初始化，训练时 dropout 和各层表示变化会改变近邻。
2. 表示分支使用增强图 $W=A_g+0.4 A_f$。初始投影为 $P=X\Theta_0$，商品表示 $E_0=\operatorname{ReLU}(\operatorname{mean}_{W_0}(P))+0.5P$。加权邻居均值按每行的权重和归一化。进入每个 ASS 前将表示逐行归一化到长度 $\sqrt{d_{hidden}}$，默认 $d_{hidden}=64$，抑制簇规模对下一层分数的影响。
3. 分配分支使用 $U=W+R=T+0.4 A_f$。两分支共享同一张属性图。仅有语义关联的边也参与传播，行为与语义重合时权重相加。对接收节点 $i$ 只在 $\mathcal N_i=\{j:U_{ij}>0\}$ 内计算注意力。

$$
s_{ij}=\operatorname{LeakyReLU}([e_i\Vert e_j]\theta),\quad
\alpha_{ij}=\frac{U_{ij}\exp(s_{ij})}{\sum_{k\in\mathcal N_i}U_{ik}\exp(s_{ik})},\quad
M_i=\sum_{j\in\mathcal N_i}\alpha_{ij}e_j .
$$

官方 DGL 实现只在入边上做 softmax。这里将行为次数和语义补边权重一起放入归一化，该式等价于在邻居上做 $\operatorname{softmax}(s+\log U)$，每条边的权重只计一次。实现先减去每行邻居的最大分数，再计算加权指数和。空行返回零消息。商品层使用稀疏 COO，簇层使用稠密矩阵。 [SLL 和注意力](dese.py)

### ASS、全树损失与解码

分配分支将 $M+0.5E$ 按列中心化后逐行 L2 归一化，得到 $Z$。在关闭 dropout 的初始化前向中，每层对当前 $Z$ 做 12 次球面 K-means 迭代，初始化可训练的簇原型。之后由 Adam 联合更新。用有符号余弦相似度直接计算分配，避免全负分数被截成相同值。表示分支保留 ReLU 和残差。

$$
S=\operatorname{softmax}_{\rm row}\!\left(Z\widehat{\Theta}_2^\top /\tau\right),\qquad
H=\operatorname{ReLU}(\operatorname{mean}_{W}(E\Theta_1))+0.5 E .
$$

按式 (12) 递归聚合 $E'=S^\top H$、$A'_g=S^\top A_g S$。额外转移次数按同一分配计算 $R'=S^\top R S$，所以 $T'=A'_g+R'=S^\top T S$。两张行为图都保留粗化产生的对角项。下一层用新簇表示重建语义图。四层使用浮点软分配，梯度可从上层回传到商品层。 [模型实现](dese.py)

**全树软结构熵，式 (2)–(6)**。商品到第 $l$ 层的直接分配为 $C_l=S_1\cdots S_l$，$C_0=I$。所有层的度和割边都以增强商品图 $W_0$ 为准。令 $d=W_0\mathbf{1}$，$v_l=C_l^\top d$，$g_l=v_l-\operatorname{diag}(C_l^\top W_0 C_l)$，根体积 $v_5=\sum_i d_i$，$S_5=\mathbf{1}$。从商品层到最粗层共计五项。

$$
H_{sa}=-\frac{1}{v_5}\sum_{l=0}^{4}\sum_i g_l[i]\log_2\frac{v_l[i]+\epsilon}{(S_{l+1}v_{l+1})[i]+\epsilon}.
$$

**边重构与抗坍塌约束**。在 $W_0$ 的非零位置取正边，从其非对角零位置均匀有放回采样等量负边。式 (13) 使用 $2-\lVert E_0[i]-E_0[j]\rVert_2$ 作为二分类 logit，正负样本的交叉熵总和除以正边数。官方代码对正负样本一起取均值，且负样本取自原行为图。

令 $p_l=\mathbf{1}^\top C_l/N$ 表示整张商品图分到各簇的质量，$c_l$ 是当层列数。全局均衡项让商品分散到不同簇，行熵项鼓励每个节点做出明确选择。计算时从 $p_0=\mathbf{1}^\top/N$ 开始递推 $p_l=p_{l-1}S_l$，因此大簇中的每件商品都参与下一层的负载统计。列数为 1 的层跳过正则。

$$
L=0.2H_{sa}+0.5L_{ce}+\sum_{l=1}^{4}
\frac{0.35D_{\rm KL}(p_l\Vert \mathcal U_{c_l})+0.08\,\operatorname{mean}_i H(S_l[i,:])}{\ln c_l}.
$$

每轮更新整棵树一次。默认 600 轮，初始学习率 0.001，余弦衰减，梯度范数上限 10，SLL dropout 0.05。分配温度从 0.025 线性降到 0.004。最终一轮关闭 dropout 并使用终温推理。`training.json` 中的 `assignment_regularization` 已含两个系数，`se_bits` 和 `ce` 为乘系数前的值。 [联合优化](hierarchy.py) · [回归测试](test_sid.py)

### 从聚类到五位 SID

按照 Algorithm 1 第 23–28 行，在每层对商品的累计分配 $C_l$ 逐行取最大值列号，保存完整的原始细到粗标签。独立取最大值时，同一细簇可能跨越两个粗前缀。导出时将标签逆序，从粗到细对 `(父前缀编号, 本层原始标签)` 的不同组合做连续编号。这样能保留每件商品的原始决策，同时让每个导出的子编号唯一对应一个父编号。实际前缀数量可能大于本层原始簇数。 [前缀编码](export_sid.py)

再将 33 件无训练边商品按原始文本向量与冻结子簇中心的余弦相似度逐层路由。最后在最细前缀内按 GrIS 商品号升序，从 0 开始赋予第五位。原始簇占用、跨前缀拆分及消歧统计分别写入训练记录和码本统计。

## Beauty 码本验证

### 种子 42

下表的硬结构熵与簇内转移占比使用同一张 12,068 个商品的训练转移计数图。硬结构熵从单层的 12.6721 bit 开始，逐级减去对应硬分组的熵增益。软结构熵使用各自的增强图与软分配。基线的 33 件冷商品共用特殊前缀，表中 GrIS 占用按它的非负编号统计。DeSE-SID 将这些商品路由到已有前缀。 [GrIS T5 统计](../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/recdmon-t5/seed-42/sid.json) · [GrIS Qwen 统计](../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/recdmon/seed-42/sid.json)

| 方法 | 实际五位容量 | 最细层簇内转移占比 | 最细层簇内文本余弦 | 硬结构熵，bit |
|---|---|---:|---:|---:|
| GrIS RecDMoN T5 | `[6,36,216,1219,58]` | 13.08% | 0.9011 | 10.0950 |
| DeSE 加权 K=3 T5，修复前 | `[1,1,1,935,367]` | 18.93% | 0.8549 | 11.5894 |
| DeSE-SID T5，当前 | `[6,36,216,1222,46]` | 15.13% | 0.8878 | 9.6476 |
| GrIS RecDMoN Qwen | `[6,35,210,1235,35]` | 14.12% | 0.6499 | 9.8847 |
| DeSE 加权 K=3 Qwen，修复前 | `[1,1,1,946,389]` | 21.13% | 0.5041 | 11.5458 |
| DeSE-SID Qwen，当前 | `[6,36,216,1219,51]` | 17.26% | 0.6215 | 9.6027 |

簇内转移占比是端点共享前缀的训练转移次数占比，大桶会提高这一比例。文本余弦先对每个有同簇同伴的训练图商品求它与其他成员的平均余弦，再按商品等权平均。当前两组相对各自 GrIS 基线有更多行为转移落在同一细簇，簇内文本相似度略低。两套码本的推荐指标见下方四卡实验。

| 逐位诊断，从粗到细 | T5 | Qwen |
|---|---|---|
| 累计分配 argmax 的原始簇数 | 6 / 36 / 216 / 1,220 | 6 / 36 / 216 / 1,219 |
| 跨父前缀新增编号数 | 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 |
| 最大值并列的商品数 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 平均最大概率 | 0.9997 / 0.9995 / 0.9986 / 0.9927 | 1.0000 / 0.9999 / 0.9998 / 0.9960 |
| 训练转移保留比例 | 56.76% / 43.02% / 28.96% / 15.13% | 60.67% / 43.09% / 30.31% / 17.26% |
| 硬结构熵增益，bit | 1.2952 / 0.7587 / 0.6131 / 0.3575 | 1.3178 / 0.7594 / 0.5905 / 0.4017 |

种子 42 下，T5 的 1,220 个原始细簇中有 2 个各自对应两个粗前缀，编码后占用 1,222 个细前缀。Qwen 占用 1,219 个细前缀。两套 SID 都经过同型号 GPU 的独立复跑，逐轮损失、聚类标签、节点映射、两种商品索引和统计文件一致。

### 层宽、正则和随机种子对照

种子 42 下，每组均训练 600 轮，使用相同的初始化方法、学习率和温度计划。以下消融分别修改候选层宽或正则系数，表中 Gini 按最细前缀内的全目录商品数计算。

| 参数变化 | T5 实际容量 | T5 Gini | Qwen 实际容量 | Qwen Gini |
|---|---|---:|---|---:|
| `--widths 1296 216 36 6` | `[6,36,216,1290,42]` | 0.3058 | `[6,36,216,1292,37]` | 0.3140 |
| `--balance-weight 0 --entropy-weight 0` | `[6,36,214,1211,41]` | 0.4122 | `[6,36,216,1219,59]` | 0.4010 |
| 当前默认配置 | `[6,36,216,1222,46]` | 0.2992 | `[6,36,216,1219,51]` | 0.3170 |

在原来 1,296 个候选细簇下，两种编码器都恢复了 6、36、216 个粗层前缀。关闭两项正则后仍有多层有效分配，最细层 Gini 上升。两项正则在本组对照中的收益主要体现在负载分布。默认配置的三个种子都产生了四级有效前缀。

| 种子 | T5 实际容量 | T5 叶桶 P95 | Qwen 实际容量 | Qwen 叶桶 P95 |
|---|---|---:|---|---:|
| 42 | `[6,36,216,1222,46]` | 19 | `[6,36,216,1219,51]` | 20 |
| 43 | `[6,36,216,1199,110]` | 21 | `[6,36,215,1223,56]` | 19 |
| 44 | `[6,36,216,1220,30]` | 19 | `[6,36,216,1223,62]` | 20 |

## 待讨论问题

1. 第五位容量是否需要硬上限？目前由实际最大桶决定，T5 三个种子的最大桶为 30–110。若制定上限，需要明确允许怎样重分配超大桶，以及是否接受由此改变累计 argmax 路径。
2. 语义与行为的权衡如何确定？可以在训练图内独立比较残差强度与语义边权系数，同时观察计数图硬熵、训练转移保留率和同编码器的簇内余弦。
3. 是否要让 SLL 投影随损失学习？二值 top-K 使独立投影器得不到梯度。可学习的连续边权将改变论文式 (7) 的构图假设，需要单独消融。

## 运行

在本目录下使用 Linux 和 Python 3.10+。安装适合本机的 PyTorch，再安装依赖。本次验证使用 Python 3.10、PyTorch 2.8.0+cu126、NumPy 2.2.6、SciPy 1.15.2 和 Sentence Transformers 5.1.0。核对过的 Sentence-T5-base 快照为 `fc5d4628481afbbaaacd7af6bb07cf9d3865f781`。

```bash
python -m pip install -r requirements.txt
python main.py --device auto --seed 42
```

默认复用 `cache/Beauty` 中的输入。首次运行若无缓存，会从 Stanford SNAP 下载 `reviews_Beauty_5.json.gz` 和 `meta_Beauty.json.gz`，并用 `sentence-transformers/sentence-t5-base` 生成 768 维向量。默认编码批量为 48。`--device auto` 优先使用 CUDA，也可以指定 `cpu` 或 `cuda:0`。

若有 GrIS 缓存，可直接指定其 `cache` 根目录，下面的路径需与实际缓存位置一致。程序会核对 ASIN 顺序并优先读取 `gensid/Beauty/Beauty.emb-sentence-t5-base-td.npy`，也支持 `AmazonReviews2014/Beauty/processed/sentence-t5-base.sent_emb`。

```bash
python main.py --gris-cache /tmp/gris-repro-assets/cache --device cuda:0 --seed 42
```

若要从本地原始文件重新编码，可指定包含两个 gzip 文件的目录及同款 T5 的本地快照。下例的路径需替换为实际目录。编码器使用商品文本，训练图使用行为序列。

```bash
python main.py --raw-dir /path/to/Beauty/raw \
  --model-path /path/to/sentence-t5-base --cache-dir cache/reencoded \
  --output-dir outputs/reencoded --device cuda:0
```

`--raw-dir` 与 `--gris-cache` 二选一。指定 `--model-path` 时需要商品元数据。`--init-steps 0` 可跳过原型预热，`--temperature` 与 `--final-temperature` 控制分配温度。`--epochs` 控制整棵树的联合更新次数，`--neighbors 0` 可关闭语义补边，`--link-weight 0` 可关闭边重构。用 `--output-dir` 为不同实验保留各自的结果。查看选项或运行离线小图测试可执行以下命令。

```bash
python main.py --help
python -m unittest -v test_sid
```

### Qwen 编码对照

使用与 GrIS 相同的 `Qwen3-Embedding-0.6B` 缓存向量。下例给出本机路径。向量行与 `cache/Beauty/items.json` 中的 ASIN 顺序对齐，每件商品为 1024 维。指定外部向量后，入口直接读取该文件，并校验维度、浮点类型及有限值。`--embedding-path` 与 `--model-path` 互斥。

```bash
python main.py --embedding-path /tmp/gris-repro-assets/cache/gensid/Beauty/Beauty.emb-Qwen3-Embedding-0.6B-td.npy \
  --embedding-name Qwen3-Embedding-0.6B \
  --device cuda:1 --seed 42 --output-dir outputs/Beauty/bottom_up/balanced_k3/qwen
```

### 复现对照组

下例使用 T5，将每组写到独立目录。复现 Qwen 时在对应命令中添加上面的 `--embedding-path` 与 `--embedding-name` 参数，并为 Qwen 指定单独的输出目录。

```bash
python main.py --seed 43 --output-dir outputs/Beauty/ablations/t5/seed43
python main.py --seed 44 --output-dir outputs/Beauty/ablations/t5/seed44
python main.py --widths 1296 216 36 6 --output-dir outputs/Beauty/ablations/t5/width1296
python main.py --balance-weight 0 --entropy-weight 0 --output-dir outputs/Beauty/ablations/t5/no_regularization
```

### 输出文件

默认 T5 输出到 `outputs/Beauty/bottom_up/balanced_k3/`。外部向量未指定目录时，使用该目录下以向量文件主名命名的子目录。Qwen 命令显式指定了 `outputs/Beauty/bottom_up/balanced_k3/qwen/`。运行结束时打印实际 `--rq_codebook_size`。使用不同设置时可指定其他 `--output-dir`。

| 文件 | 内容 |
|---|---|
| `Beauty.sem_ids` | ASIN → 五位整数，直接由 TIGER 读取 |
| `Beauty.index.json` | 零基商品号 → `<a_…> <b_…> <c_…> <d_…> <z_…>` |
| `graph_hierarchy_labels.json` | `paper_fine_to_coarse_graph_labels` 为仅训练图、细到粗的原始 argmax。其他字段为重编号后的层次标签，具体方向和范围由字段名标明。 |
| `graph_hierarchy_node_map.csv` | 训练图行 → GrIS 零基商品号 |
| `sid_stats.json` | 实际词表、各桶负载、Gini 和消歧前后的碰撞率。`utilization` 针对紧凑编号，原始簇利用率见训练记录中的 `raw_used_clusters / configured_clusters`。 |
| `training.json` | 参数、划分、损失历史、软结构熵与硬树统计。`transition_retention` 是同一前缀内的训练转移比例。`adjacent_used_clusters` 统计相邻层 $S_l$ 的逐行 argmax，`raw_used_clusters` 统计累计分配 $C_l$ 的逐行 argmax，`clusters` 为实际导出前缀数。 |

## Beauty 四卡对照实验

T5 和 Qwen 分别指生成商品码本的 Sentence-T5-base 和 Qwen3-Embedding-0.6B。四组均使用 GrIS 原版 TIGER 的 T5 编解码器、分词器、束搜索和评估器。训练入口从 GrIS Beauty `recdmon-t5/seed-42` 读取参数，核对原始数据划分和验证用户。种子为 42。 [多卡入口](train_tiger.py) · [GrIS 主干设置](../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/recdmon-t5/seed-42/effective-config.json)

| 项目 | 设置 |
|---|---|
| 主干 | 4 层编码器、4 层解码器，`d_model=128`、`d_ff=1024`、6 头、`d_kv=64`，ReLU，dropout 0.1 |
| 词表 | 商品 1,535，用户 2,000，PAD 和 EOS 各 1，总计 3,537，模型共有 4,912,384 个可训练参数 |
| 序列与生成 | 最多 20 件历史商品，5 位 SID，束宽 20，取前 10 个候选 |
| 优化 | FP32，AdamW，学习率 0.0003，权重衰减 0.05，梯度范数上限 1.0，预热 10,000 步后余弦衰减 |
| 分布式训练 | 4 张 GTX 1080 Ti，NCCL DDP，训练全局批量 512、每卡 128，评估全局批量 32、每卡 8 |
| 模型选择 | 最多 150 轮，每轮在与基线相同的 4,473 名用户上验证，验证 NDCG@10 严格提升时保存模型，连续 20 轮无改善早停。最终加载最佳权重，评估全部 22,363 名测试用户 |

| 码本 | 实际各位容量 | 训练配置 | 第五位预留 |
|---|---|---|---:|
| GrIS T5 | `[6,36,216,1219,58]` | `[6,36,216,1219,58]` | 0 |
| DeSE-SID T5 | `[6,36,216,1222,46]` | `[6,36,216,1222,55]` | 9 |
| GrIS Qwen | `[6,35,210,1235,35]` | `[6,35,210,1235,49]` | 14 |
| DeSE-SID Qwen | `[6,36,216,1219,51]` | `[6,36,216,1219,58]` | 7 |

四组共用 1,535 个商品 token 的预算。预留位置参与输出 softmax，只扩展最后一位容量，保留各码本原有的商品 token 编号。各组的用户 token 从 1,536 开始，EOS 为 3,536。加载权重时应配合对应的 `effective-config.json` 和商品 SID。原始单卡 GrIS Qwen 的商品词表为 1,521，本次四卡版本将用户 token 和 EOS 编号整体后移 14。

GrIS 使用种子 42 的归档码本，入口核对其 SHA-256 并保留 33 件冷商品的 `[-1,-1,-1,-1,r]` 编码。DeSE-SID 通过文本将这批商品路由到已有前缀。四组均覆盖 12,101 件商品，每件商品的五位 SID 唯一。 [GrIS T5 来源](../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/recdmon-t5/seed-42/sid.json) · [GrIS Qwen 来源](../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/recdmon/seed-42/sid.json)

每轮对 131,413 个训练样本做一次全局随机排列，四张卡按位置交错取样。前 256 批每批 512 条，最后 341 条按 86、85、85、85 分配。每卡将局部平均损失乘以 $4n_{\mathrm{local}}/n_{\mathrm{global}}$，DDP 汇总后得到按样本等权的梯度。每轮优化器和调度器各更新 257 次，完整计划为 38,550 步。各卡使用独立的 dropout 随机流。全局采样器以 42 为种子单独打乱样本，因此单卡基线与多卡运行的批次顺序和随机掩码有差异。评估时汇总各卡预测，去掉末批补齐行，再逐行校验用户顺序和测试目标。

### 四卡验证与测试结果

四组均按验证 NDCG@10 选择模型。测试集含 22,363 名用户，每人留出一个目标商品。

| 码本 | 最佳轮 | 停止轮 | 验证 NDCG@10 | 测试 Recall@5 | 测试 Recall@10 | 测试 NDCG@5 | 测试 NDCG@10 | Top 10 命中人数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GrIS T5 | 48 | 68 | 4.8077% | 4.1497% | 6.7343% | 2.6743% | 3.5063% | 1,506 |
| DeSE-SID T5 | 59 | 79 | 5.2706% | 4.6148% | 7.5035% | 2.8969% | 3.8270% | 1,678 |
| GrIS Qwen | 65 | 85 | 5.4143% | 4.6461% | 7.3022% | 2.9774% | 3.8284% | 1,633 |
| DeSE-SID Qwen | 66 | 86 | 5.1312% | 4.6058% | 7.6913% | 2.8988% | 3.8889% | 1,720 |

下表用未舍入的测试指标计算同一文本编码器下 DeSE-SID 相对四卡 GrIS 的变化。

| 编码器 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|
| T5 | +11.21% | +11.42% | +8.33% | +9.15% |
| Qwen | -0.87% | +5.33% | -2.64% | +1.58% |

逐一核对了四组测试用户、目标 ASIN 和商品编号，并按原始预测复算四项指标。四组 Top 10 预测均未使用预留的 token。结果对应单个种子 42。

| 码本 | 最佳模型 | 实际参数 | 测试结果 | 训练与验证 | 逐用户 Top 10 |
|---|---|---|---|---|---|
| GrIS T5 | [权重](outputs/Beauty/gris_ddp/recdmon-t5/seed-42/checkpoints/best.pth) | [配置](outputs/Beauty/gris_ddp/recdmon-t5/seed-42/effective-config.json) | [指标](outputs/Beauty/gris_ddp/recdmon-t5/seed-42/metrics.json) | [曲线](outputs/Beauty/gris_ddp/recdmon-t5/seed-42/validation-curve.json) | [预测](outputs/Beauty/gris_ddp/recdmon-t5/seed-42/test-predictions.npz) |
| DeSE-SID T5 | [权重](outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/checkpoints/best.pth) | [配置](outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/effective-config.json) | [指标](outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/metrics.json) | [曲线](outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/validation-curve.json) | [预测](outputs/Beauty/bottom_up/balanced_k3/tiger/seed-42/test-predictions.npz) |
| GrIS Qwen | [权重](outputs/Beauty/gris_ddp/recdmon/seed-42/checkpoints/best.pth) | [配置](outputs/Beauty/gris_ddp/recdmon/seed-42/effective-config.json) | [指标](outputs/Beauty/gris_ddp/recdmon/seed-42/metrics.json) | [曲线](outputs/Beauty/gris_ddp/recdmon/seed-42/validation-curve.json) | [预测](outputs/Beauty/gris_ddp/recdmon/seed-42/test-predictions.npz) |
| DeSE-SID Qwen | [权重](outputs/Beauty/bottom_up/balanced_k3/qwen/tiger/seed-42/checkpoints/best.pth) | [配置](outputs/Beauty/bottom_up/balanced_k3/qwen/tiger/seed-42/effective-config.json) | [指标](outputs/Beauty/bottom_up/balanced_k3/qwen/tiger/seed-42/metrics.json) | [曲线](outputs/Beauty/bottom_up/balanced_k3/qwen/tiger/seed-42/validation-curve.json) | [预测](outputs/Beauty/bottom_up/balanced_k3/qwen/tiger/seed-42/test-predictions.npz) |

### 复现四卡训练

在本目录使用原 GrIS 训练环境和 Beauty 缓存。本机采用的额外依赖包括 `accelerate==1.8.1`、`datasets==4.8.5`、`tensorboard==2.19.0`、`PyYAML==6.0.2`。下例将复跑结果写至独立目录。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
gris_runs=../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty
dese_sids=outputs/Beauty/bottom_up/balanced_k3
train_beauty() {
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$GRIS_PYTHON" -m torch.distributed.run \
    --standalone --nproc-per-node=4 train_tiger.py \
    --reference-dir "$gris_runs/recdmon-t5/seed-42" \
    --sid-dir "$1" --output-dir "outputs/Beauty/repeat-ddp/$2/seed-42"
}
train_beauty "$gris_runs/recdmon-t5/seed-42" gris-t5
train_beauty "$gris_runs/recdmon/seed-42" gris-qwen
train_beauty "$dese_sids" dese-t5
train_beauty "$dese_sids/qwen" dese-qwen
```

## 纯文本 K=3 对照

在 Beauty 种子 42 的实验中，纯文本组的文本近邻同簇率更高，T5 与 Qwen 的测试 Recall@10 分别比混合图低 1.3057 和 1.1492 个百分点。

本组只用商品目录和冻结的商品文本向量生成 DeSE-SID。T5 与 Qwen 分别沿用上方两套商品向量。四层宽度 1,224 → 216 → 36 → 6、600 轮联合优化、分配温度、损失权重与前缀导出规则和混合图组一致。下游推荐仍从 Beauty 的用户历史预测下一件商品，使用上方四卡 TIGER 设置。

### 文本图与聚合

1. 读取 12,101 个 ASIN 和相同顺序的向量。直接对原始向量做 L2 归一化，分块计算双精度余弦相似度。每件商品排除自身，取最相似的 3 件，并列时优先取商品编号较小者。每组得到 36,303 个有向近邻选择。
2. 有向近邻矩阵 $B$ 按 $A_0=(B+B^\top)/2$ 对称化，单向选择权重为 0.5，互选为 1。T5 得到 27,870 条无向边，含 8,433 条互选边。Qwen 得到 26,955 条无向边，含 9,348 条互选边。对称化后每件商品的度可以超过 3。
3. 商品特征在构图后按全目录均值中心化，再按基线方法输入 ASS。表示传播和注意力直接使用文本图，结构熵与边重构也在这张图上计算。各层只按 $A_{l+1}=S_l^\top A_l S_l$ 聚合。关闭动态 SLL 补边，移除行为图和重复转移次数。原先需要单独路由的 33 件冷商品也直接参与训练。这组对照同时改变了构图方式和参与聚合的商品范围。

[纯文本入口](main.py) · [近邻图与聚合](hierarchy.py) · [测试](test_sid.py)

下表在相同编码器的全部 12,101 件商品上重新计算。近邻同簇率为 36,303 个有向近邻对中共享前四位的比例。簇内余弦先对每件商品与其最细簇内其他商品的余弦取平均，再对有同簇伙伴的商品等权平均。

| 商品向量 | 构图方式 | 实际五位容量 | 近邻同簇率 | 簇内余弦 | 最细簇 Gini |
|---|---|---|---:|---:|---:|
| T5 | 行为与文本 | `[6,36,216,1222,46]` | 27.68% | 0.8878 | 0.2992 |
| T5 | 纯文本 | `[6,36,216,1212,45]` | 74.44% | 0.9217 | 0.3081 |
| Qwen | 行为与文本 | `[6,36,216,1219,51]` | 36.86% | 0.6214 | 0.3170 |
| Qwen | 纯文本 | `[6,36,214,1204,52]` | 81.31% | 0.7260 | 0.3163 |

### 纯文本与混合图的下游对照

两套纯文本码本各有 12,101 个唯一的五位 SID。为与混合图对齐模型参数量，第五位分别为 T5 和 Qwen 预留 20 和 23 个位置，训练容量为 `[6,36,216,1212,65]` 与 `[6,36,214,1204,75]`，模型共 4,912,384 个参数。各组用同一批 4,473 名验证用户的 NDCG@10 选择最佳轮次，加载最佳权重后评估 22,363 名测试用户。四组测试值均按逐用户预测重新核对。

| 向量 | 构图 | 最佳轮 | 停止轮 | 验证 NDCG@10 | 测试 Recall@5 | 测试 Recall@10 | 测试 NDCG@5 | 测试 NDCG@10 | Top 10 命中人数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T5 | 行为与文本 | 59 | 79 | 5.2706% | 4.6148% | 7.5035% | 2.8969% | 3.8270% | 1,678 |
| T5 | 纯文本 | 81 | 101 | 4.5995% | 3.9440% | 6.1977% | 2.5317% | 3.2585% | 1,386 |
| Qwen | 行为与文本 | 66 | 86 | 5.1312% | 4.6058% | 7.6913% | 2.8988% | 3.8889% | 1,720 |
| Qwen | 纯文本 | 71 | 91 | 4.8386% | 4.1631% | 6.5421% | 2.6950% | 3.4564% | 1,463 |

相对变化以同一编码器的行为与文本混合图为基准，用未舍入的测试指标计算。人数差为纯文本组减去混合图组。

| 向量 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Top 10 命中人数差 |
|---|---:|---:|---:|---:|---:|
| T5 | -14.53% | -17.40% | -12.61% | -14.86% | -292 |
| Qwen | -9.61% | -14.94% | -7.03% | -11.12% | -257 |

| 向量 | 构图与聚合 | 纯文本码本 | 最佳模型 | 推荐评估 |
|---|---|---|---|---|
| T5 | [近邻](outputs/Beauty/text_only_k3/t5/text_knn_neighbors.npy) · [记录](outputs/Beauty/text_only_k3/t5/training.json) | [SID](outputs/Beauty/text_only_k3/t5/Beauty.sem_ids) · [统计](outputs/Beauty/text_only_k3/t5/sid_stats.json) | [权重](outputs/Beauty/text_only_k3/t5/tiger/seed-42/checkpoints/best.pth) · [配置](outputs/Beauty/text_only_k3/t5/tiger/seed-42/effective-config.json) | [曲线](outputs/Beauty/text_only_k3/t5/tiger/seed-42/validation-curve.json) · [测试](outputs/Beauty/text_only_k3/t5/tiger/seed-42/metrics.json) · [预测](outputs/Beauty/text_only_k3/t5/tiger/seed-42/test-predictions.npz) |
| Qwen | [近邻](outputs/Beauty/text_only_k3/qwen/text_knn_neighbors.npy) · [记录](outputs/Beauty/text_only_k3/qwen/training.json) | [SID](outputs/Beauty/text_only_k3/qwen/Beauty.sem_ids) · [统计](outputs/Beauty/text_only_k3/qwen/sid_stats.json) | [权重](outputs/Beauty/text_only_k3/qwen/tiger/seed-42/checkpoints/best.pth) · [配置](outputs/Beauty/text_only_k3/qwen/tiger/seed-42/effective-config.json) | [曲线](outputs/Beauty/text_only_k3/qwen/tiger/seed-42/validation-curve.json) · [测试](outputs/Beauty/text_only_k3/qwen/tiger/seed-42/metrics.json) · [预测](outputs/Beauty/text_only_k3/qwen/tiger/seed-42/test-predictions.npz) |

### 复现纯文本实验

下例使用已有的 `cache/Beauty/items.json`、同目录 T5 向量和 GrIS 缓存中的 Qwen 向量。`--text-only` 可在只有商品目录和向量的环境中生成 SID。`text_knn_neighbors.npy` 的每行保存该商品按余弦相似度降序排列的 3 个零基邻居编号。复跑时使用新的输出目录，训练阶段再加载用户交互。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
trial=outputs/Beauty/repeat-text-only-k3
reference=../../RecModel-Analysis/paper/GrIS/results/per_seed/Beauty/recdmon-t5/seed-42
"$GRIS_PYTHON" main.py --text-only --neighbors 3 --seed 42 --device cuda:0 \
  --output-dir "$trial/t5"
"$GRIS_PYTHON" main.py --text-only --neighbors 3 --seed 42 --device cuda:0 \
  --embedding-path "$GRIS_ASSETS/cache/gensid/Beauty/Beauty.emb-Qwen3-Embedding-0.6B-td.npy" \
  --embedding-name Qwen3-Embedding-0.6B --output-dir "$trial/qwen"
for encoder in t5 qwen
do
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$GRIS_PYTHON" -m torch.distributed.run \
    --standalone --nproc-per-node=4 train_tiger.py \
    --reference-dir "$reference" --sid-dir "$trial/$encoder"
done
```

## 历史实验 · 自顶向下局部分裂与 RecDMoN

下表为旧版局部训练和已有 RecDMoN 基线的 TIGER 测试结果。旧版按父簇训练，加入均衡、行熵和空分支修复，T5 与 Qwen 词表分别为 `[6,36,216,1265,95]` 和 `[6,36,216,1273,80]`。四组均使用 Beauty、种子 42、4,473 位验证用户和 22,363 位测试用户。

| 码本与编码器 | 最佳轮次 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| 旧版局部分裂 T5 | 55 | 4.0245% | 6.2872% | 2.6092% | 3.3371% |
| 旧版局部分裂 Qwen | 74 | 3.7741% | 6.1620% | 2.4646% | 3.2255% |
| RecDMoN T5 | 65 | 4.3286% | 6.9534% | 2.7317% | 3.5764% |
| RecDMoN Qwen | 69 | 4.5969% | 7.4990% | 2.9495% | 3.8875% |

旧版产物保存在 [T5 码本](outputs/Beauty/Beauty.sem_ids) · [T5 配置](outputs/Beauty/tiger/seed-42/requested-config.json) · [T5 结果](outputs/Beauty/tiger/seed-42/command-result.json) · [Qwen 码本](outputs/Beauty/qwen/Beauty.sem_ids) · [Qwen 配置](outputs/Beauty/qwen/tiger/seed-42/requested-config.json) · [Qwen 结果](outputs/Beauty/qwen/tiger/seed-42/command-result.json)
