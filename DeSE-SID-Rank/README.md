# Beauty 上的结构熵码本、图先验与 T5 生成

在全部 22,363 名测试用户上，**四层结构熵树先验引导的 T5 束搜索得到 6.0037% NDCG@10**，前十名命中 2,275 人。引入多路图召回、LightGBM 和 T5 重排后，NDCG@10 为 **7.0408%**，命中 2,575 人。单独替换 SID 后，沿用原生 TIGER 束搜索的结果为 3.7570%。本次种子为 42。 [逐用户复算与配对区间](outputs/Beauty/seed-42/ranking/audit.json) · [原生 T5 结果](outputs/Beauty/seed-42/tiger/seed-42/command-result.json)

## 完整测试结果

每人只有一件目标商品。目标排名为 $r\leq 10$ 时，该用户的 NDCG@10 为 $1/\log_2(r+1)$，其余用户计零。分母始终为 22,363，候选未覆盖的目标也计零。表中三组目录束搜索都从 12,101 件商品的合法 SID 树开始，每步至多保留 20 个前缀，过滤最近 20 件可见商品。两组 48 候选重排只在各自召回的 48 件商品上计算 T5 分数。

| 方案 | 测试 NDCG@10 | 测试 Recall@10 | Top 10 命中人数 |
|---|---:|---:|---:|
| 既有最佳原生 TIGER，Swing 方案四 | 3.9603% | 7.7092% | 1,724 |
| 新码本，原生 TIGER | 3.7570% | 7.3157% | 1,636 |
| 新码本，目录约束和历史过滤 | 4.4680% | 8.3352% | 1,864 |
| 新码本，目录束搜索与平坦转移先验 | 6.1022% | 10.0836% | 2,255 |
| **新码本，目录束搜索与四层树先验** | **6.0037%** | **10.1731%** | **2,275** |
| 平坦转移先验单独打分 | 5.2672% | 8.4157% | 1,882 |
| 原 DeSE-SID 树先验单独打分 | 5.2230% | 8.6482% | 1,934 |
| 新树先验单独打分 | 5.3273% | 8.7555% | 1,958 |
| 新树先验召回 48 件，T5 重排 | 5.9807% | 10.1105% | 2,261 |
| 多路召回，LightGBM 移除四个树特征 | 6.8662% | 11.1747% | 2,499 |
| 多路召回，完整 LightGBM | 7.0359% | 11.3804% | 2,545 |
| **多路召回，完整 LightGBM 与 T5 重排** | **7.0408%** | **11.5146%** | **2,575** |

[全目录树先验生成](outputs/Beauty/seed-42/ranking/beam-tree-test.json) · [平坦先验对照](outputs/Beauty/seed-42/ranking/beam-flat-test.json) · [目录约束对照](outputs/Beauty/seed-42/ranking/beam-none-test.json) · [排序与重排](outputs/Beauty/seed-42/ranking/test.json) · [固定转移图换树](outputs/Beauty/seed-42/ranking/tree-control-test.json)

## 哪部分改善了排名

- **转移信息在生成阶段贡献最大。** 同一份四卡 T5 权重，目录约束与历史过滤合计提高 0.7109 个百分点。再加入四层树先验后提高 1.5358 个百分点，用户配对 95% 区间为 [1.3342, 1.7386]。相对既有最佳原生 TIGER，总差值为 +2.0434 个百分点。
- **树平滑的作用取决于打分方式。** 固定有向转移图和单独打分规则，换掉原 DeSE-SID 树提高 0.1043 个百分点，配对近似 95% 区间为 [0.0440, 0.1646]。与平坦转移先验相比提高 0.0601 个百分点，区间跨零。目录束搜索中树先验比平坦先验多命中 20 人，但 NDCG@10 低 0.0985 个百分点，区间为 [−0.1713, −0.0263]。平坦组同样使用新 SID 和合法前缀约束，只去掉了转移概率的四级平滑。
- **学习排序中树特征有独立增益。** 保持同一个含树召回的候选池，加入树先验概率、相对平坦先验的比值、与末件商品共享的编码位数和桶内热度名次，提高 0.1697 个百分点，区间为 [0.0679, 0.2718]。完整排序再加 T5 提高 0.0050 个百分点，区间为 [−0.0759, 0.0861]。这两组 7% 左右的结果主要来自多路图召回与学习排序。

区间以百分点计。`audit.py` 对固定模型的逐用户差值做 10,000 次配对 bootstrap。原树替换对照在 `compare_trees.py` 中采用配对均值加减 1.96 倍标准误。两种区间都只衡量用户抽样波动，训练种子间的差异仍需多次训练评估。 [审计代码](audit.py) · [树对照代码](compare_trees.py)

## 从论文第 4.1 节到推荐码本

DeSE 第 4.1 节的 Structural Quantification 指**用可微的软分配结构熵度量分层聚类的编码代价**。一个商品在训练时可以按概率分到多个簇。令 $W$ 为图的对称边权，$d=W\mathbf 1$，$V=\sum_i d_i$。将从叶子到某一层的分配矩阵连乘，得到商品到该层的累计分配 $C$。若 $c$ 是其中一个簇的概率列，簇体积为 $v=c^\top d$，软割边为 $g=v-c^\top Wc$。若该簇对父节点的分配为 $s$，父节点体积向量为 $v_{\rm parent}$，则该簇贡献为

$$
\frac{g}{V}\log_2\frac{s^\top v_{\rm parent}}{v}.
$$

对所有非根节点求和就得到软结构熵。单一归属时，分子取唯一父节点的体积，恢复硬编码树的定义。在商品图上，簇内转移越密集，随机游走越常复用同一段前缀。推荐还要求把目标商品排到前十，分层压缩与商品排序需要分别验证。 [论文式 (1)–(6)](../2505.14040.pdf) · [软结构熵实现](../DeSE-SID/dese.py)

先前四种改进的原生 TIGER 测试 NDCG@10 分别为流行度校正 3.9575%、多关系结构熵 3.8513%、前缀互信息 3.7630%、逐层加权增益 3.8728%。改进三让软分配更早确定。第 100 轮，真实训练转移的软互信息增加 0.6102 bit，硬前缀互信息却降低 0.0508 bit。最终正确的四位前缀在束中多保留了 70 人，完整商品 Top 10 少命中 26 人。这里采用两项针对性改动，直接优化最终导出的离散树，并让转移信息参与商品打分。 [改进一](../DeSE-SID-Popularity/README.md) · [改进二](../DeSE-SID-Context/README.md) · [改进三诊断](../DeSE-SID-MI/diagnostics/README.md) · [改进四](../DeSE-SID-Gain/README.md)

### 容量约束下的硬结构熵

商品节点使用原 768 维 Sentence-T5-base 文本向量。对同一用户训练序列中相距 $r\leq5$ 的两件商品，令 $\Delta t$ 为评论时间差的天数，累计边权 $(0.4+0.6e^{-\Delta t/14})/r$。对称化后得到 $A$，令 $d_i=\sum_j A_{ij}$，在正边上用 $B_{ij}=\log(1+A_{ij})/(d_i d_j)^{0.18}$ 降低热门枢纽的影响。将 $B$ 与对称化的文本余弦 4 近邻图分别按总边权归一化，再按 $1:0.18$ 相加。 [建图和导出](main.py)

从商品往根依次聚成 1,224、216、36 和 6 个簇。每次在现有根子节点之上增加一层，候选簇 $C$ 的增益为

$$
\Delta H(C)=\frac{w_{\rm cross}(C)}{V}\log_2\frac{V}{\mathrm{vol}(C)}.
$$

$w_{\rm cross}$ 只计这次合并后才共享父节点的子簇间边权，按对称矩阵双向累计。用合并前后的增益差贪心选簇，再做最多四轮局部移动。每层限制商品数量，最细桶在本数据上最多 20 件。第五位按桶内训练出现次数降序编号，并列按目录顺序处理。输出宽度为 `[6,36,216,1224,20]`，12,101 条五位 SID 全部唯一。 [优化器](hard_tree.py) · [码本](outputs/Beauty/seed-42/Beauty.sem_ids) · [分桶统计](outputs/Beauty/seed-42/sid_stats.json)

在原始训练相邻计数图上，原树与新树的四级硬结构熵分别为 9.6476 和 9.5641 bit。相邻商品前四位相同的比例在训练段从 15.13% 升至 19.60%，验证从 8.01% 升至 10.75%，测试从 7.04% 升至 9.43%。新树在自身加权目标图上的结构熵为 10.0403 bit，跨树比较统一使用原始计数图。 [码本训练统计](outputs/Beauty/seed-42/training.json) · [验证对照](outputs/Beauty/seed-42/ranking/tree-control-val.json) · [测试对照](outputs/Beauty/seed-42/ranking/tree-control-test.json)

### 在生成每一位 SID 时融入方向信息

训练转移矩阵 $T$ 保留方向。距离 $r=1,\ldots,16$ 的正向转移计 $0.5^{r-1}$，反向乘 0.35。商品分布 $p$ 由训练次数加 0.5 再归一化得到。对历史商品 $i$，记 $n_i=\sum_j T_{ij}$，根概率为 1。依次计算四层前缀和商品叶子的平滑质量

$$
q_i(C)=\frac{\sum_{j\in C} T_{ij} + 50\,q_i(\mathrm{parent}(C))\,p(C)/p(\mathrm{parent}(C))}{n_i+50}.
$$

平坦先验直接从根平滑到商品。将最近 20 件历史商品的分布按距末位 $k$ 加权 $0.6^k$ 后归一化为 $q_h$，已见商品置零。令 $D(z)$ 是以 SID 前缀 $z$ 开头的商品集合，每一步保留得分最高的 20 个合法前缀

$$
F(z\mid h)=\log\sum_{j\in D(z)}q_h(j)+0.3\sum_{t=1}^{|z|}\log P_{\rm T5}(z_t\mid h,z_{<t}).
$$

每步只使用当前前缀所覆盖的概率质量，T5 对数概率逐位累加。第五位生成后再加入 0.3 倍 EOS 的对数概率。权重 0.3 沿用树先验 48 候选重排在完整验证集选出的值，平坦组沿用同一值。三种目录束搜索的完整验证 NDCG@10 为纯约束 5.8840%、平坦 7.6224%、四层树 7.6474%。 [先验](prior.py) · [目录束搜索](decode.py) · [树先验逐用户输出](outputs/Beauty/seed-42/ranking/beam-tree-test.npz)

### 多路图召回和学习排序

先合并树先验、平坦先验、邻近转移、同日共现、用户共现、正向转移、Swing 和两跳候选。将用户按种子 42 随机分三折，每次只用另外两折的训练交互重建图、码本与热度统计。查询折以训练段最后一件商品为伪目标，使用它之前的历史生成候选和特征。三折合计 1,743,754 个训练候选，含 4,923 个正样本。LightGBM 4.6.0 用二分类目标、7 个叶子和 380 轮训练，给每位用户取原始分数最高的 48 件，再加 $0.3\log P_{\rm T5}(\mathrm{SID},\mathrm{EOS}\mid h)$。测试时这 48 件覆盖 18.8302% 的目标。 [交叉拟合](prepare.py) · [候选和特征](ranking.py) · [训练参数](outputs/Beauty/seed-42/ranking/training.json) · [融合扫描](outputs/Beauty/seed-42/ranking/fusion.json)

## 划分、训练与复现

沿用 Amazon Reviews 2014 Beauty 5-core 的逐用户留二划分。198,502 次交互中，训练段有 153,776 次交互，产生 131,413 个 T5 训练样本。倒数第二件为验证目标，最后一件为测试目标。测试历史包含已发生的验证交互。建图和训练仅使用各用户的训练段。排序器的局部热度统计截止到查询历史中最后可见的日期。该协议按用户分别留出，其他用户的训练事件可能晚于当前查询时间。 [数据读取](beauty_data.py)

TIGER 用四张 GTX 1080 Ti、NCCL DDP、FP32、编码器和解码器各 4 层、隐藏维度 128、前馈维度 1,024、6 头、总词表 3,537、参数量 4,912,384。按原规则给第五位预留到 53 个位置。全局训练批量 512，评估批量 32，AdamW 学习率 0.0003，预热 10,000 步后余弦衰减。每轮用固定的 4,473 名验证用户选模，最佳第 58 轮，连续 20 轮无提升后在第 78 轮停止。融合系数使用全部 22,363 名验证用户选择。 [实际配置](outputs/Beauty/seed-42/tiger/seed-42/effective-config.json) · [T5 权重](outputs/Beauty/seed-42/tiger/seed-42/checkpoints/best.pth) · [验证曲线](outputs/Beauty/seed-42/tiger/seed-42/validation-curve.json)

在本目录运行。依赖原 `DeSE-SID/cache/Beauty`、原四卡实验及其 `effective-config.json` 指向的 GrIS 处理后缓存。当前 GrIS 环境为 Python 3.10、PyTorch 2.8.0、Transformers 4.57.3、NumPy 2.2.6、SciPy 1.15.2。直接核验归档和复跑结构熵树引导的生成使用以下命令。`audit.py` 同时读取历史 Swing 方案四的已保存预测。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
"$GRIS_PYTHON" -m unittest -v test_tree test_prior test_decode
"$GRIS_PYTHON" audit.py
"$GRIS_PYTHON" decode.py val --prior tree --device cuda:0
"$GRIS_PYTHON" decode.py test --prior tree --device cuda:0
```

完整复跑使用一个新的输出目录和缓存目录。只有 LightGBM 拟合和候选打分需要额外的 `lightgbm==4.6.0`，本机安装在 `/tmp/beauty-se-rank-deps`。生成式方案可以直接在四卡训练结束后运行 `decode.py`。下列命令还会复算两种重排及全部对照。

```bash
source ../../RecModel-Analysis/paper/GrIS/reproduce/env.sh
export BEAUTY_RANK_OUTPUT="$PWD/outputs/Beauty/repeat"
export PYTHONPATH="/tmp/beauty-se-rank-deps:$PYTHONPATH"
rank_cache=$(mktemp -d /tmp/beauty-rank.XXXXXXXX)
"$GRIS_PYTHON" main.py
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_tiger.sh
for split in train val test
do
  "$GRIS_PYTHON" prepare.py "$split" --cache "$rank_cache"
  "$GRIS_PYTHON" rank.py "$split" --cache "$rank_cache"
done
for split in val test
do
  "$GRIS_PYTHON" rescore.py "$split" --cache "$rank_cache" --device cuda:0
  "$GRIS_PYTHON" compare_trees.py "$split"
  for prior in none flat tree
  do
    "$GRIS_PYTHON" decode.py "$split" --prior "$prior" --device cuda:0
  done
done
"$GRIS_PYTHON" audit.py
```

每份新缓存都记录输入、特征生成代码、切分和文件摘要。首次候选生成后，在独立目录按同一配置重建三折样本和两个留出切分，三份特征、两份候选和两个 LightGBM 模型的 SHA256 均与首轮归档一致。`ranking/test-predictions.npz` 中的 `hybrid` 和 `beam-tree-test.npz` 中的 `preds` 都使用从 0 开始的目录商品编号，原生 TIGER 的 `target_item_id` 从 1 开始。 [重排预测](outputs/Beauty/seed-42/ranking/test-predictions.npz) · [原始生成预测](outputs/Beauty/seed-42/tiger/seed-42/test-predictions.npz) · [首轮缓存摘要](outputs/Beauty/seed-42/ranking/legacy-cache-provenance.json)
