我精读了denning_code/t4raz-osfstorage-archive/WhoDidWhatToWhom_PsyArxiv.pdf这篇文章，参考了他们提出的未来方向，准备使用qwen2.5-1.5B模型验证下面提出的假设。代码部分我给出了denning_code/t4raz-osfstorage-archive/Data他们的源代码，需要参考他们在实验设计时考虑到的一些控制策略和使用的算法或统计方法。另外要记得original/decor_homework_outline.txt这一任务前提并参考original/binding_sanity_check.py这一原代码。

我想验证的假设是：将Denning et al., (2026) 在双向模型BERT注意力权重上的发现拓展至单向模型，Qwen2.5-1.5B 内部存在特定的中高层注意力头，其句末输出向量（Head Output, 128 维）能够在未见句法结构与未见词汇上以显著高于随机水平（50%）的准确率线性解码题元角色，且解码表现强于同层汇总后的完整残差流。


刺激材料设计：50套不重复的动词与常见英文人名搭配，确保各套之间实词无重叠，人名最好是单token。每句统一加前缀“Note: ”并以句号“.”结尾。每套包含4种句型*2种角色分配（R1: A$$\to$$B；R2: B$$\to$$A），共8个句子。
R1
AS 主动简单句：Note: Alice likes Bob.
CS 主语分裂句：Note: It is Alice who likes Bob.
PS 被动简单句：Note: Bob is liked by Alice.
CO 宾语分裂句：Note: It is Bob who Alice likes.
R2
AS 主动简单句：Note: Bob likes Alice.
CS 主语分裂句：Note: It is Bob who likes Alice.
PS 被动简单句：Note: Alice is liked by Bob.
CO 宾语分裂句：Note: It is Alice who Bob likes.
每套在4种不同句型间两两配对，$$\binom{4}{2} = 6$$ 种句型组合 $$\times$$ 4 对 = 24 对，50 套合计 1,200 对，其中 600 对同角色 y=1、600 对反角色 y=0

同语义角色&同人名顺序：(AS_R1, CS_R1),(PS_R1, CO_R1),(AS_R2, CS_R2),(PS_R2, CO_R2)
反语义角色&同人名顺序：(AS_R1, PS_R2),(AS_R1, CO_R2),(CS_R1, PS_R2),(CS_R1, CO_R2),(PS_R1, AS_R2),(PS_R1,CS_R2),(CO_R1, AS_R2),(CO_R1, CS_R2)
同语义角色&反人名顺序：(AS_R1, PS_R1),(AS_R1, CO_R1), (CS_R1, PS_R1),(CS_R1, CO_R1),(AS_R2, PS_R2),(AS_R2, CO_R2),(CS_R2, PS_R2),(CS_R2, CO_R2)
反语义角色&反人名顺序：(AS_R1, CS_R2),(PS_R1, CO_R2),(CS_R1, AS_R2),(CO_R1, PS_R2)

其中“同语义角色&同人名顺序”和“反语义角色&反人名顺序”是同向映射关系，即表层人名顺序与题元角色是否相同呈正一致，赋权2.0。其他赋权1.0。以此将通过人名顺序是否翻转来获得判断捷径锁定在50%的随机概率。

Step 1：基准分布统计（Rogue Dimension Control）
将denning的coca csv文件中的句子输入 Qwen2.5-1.5B（eval 模式、torch.no_grad()）。在每句**全部 token 位置**提取（与 Denning 原版一致：参考统计量在语料句子的所有 token 上按 mask 累加；仅在 Step 2 的实验句上才取句末位置）：   
- 28 层残差流向量 $$h_l \in \mathbb{R}^{1536}$$（舍弃第 0 层词嵌入）；
- 336 个注意力头输出向量 $$z_{l,h} \in \mathbb{R}^{128}$$（在每层 model.model.layers[l].self_attn.o_proj 注册 PyTorch forward_hook，捕获其输入张量并重塑为 $$[12, 128]$$）。
跨 COCA 全部句子计算每一维的参考均值 $$\mu_{\text{ref}}$$ 与标准差 $$\sigma_{\text{ref}}$$。
Step 2：实验句表征提取与去偏标准化
将 400 个受控英文实验句输入 Qwen2.5-1.5B，同样在句末 . 位置提取 28 层残差流与 336 个 Head Output，利用 Step 1 的 COCA 统计量进行逐维度 z-score 标准化：
$$\tilde{v} = \frac{v - \mu_{\text{ref}}}{\sigma_{\text{ref}} + 10^{-8}}$$
Step 3：差值特征构造与联合 OOD 线性探测
1. 绝对差值特征：参照 Denning 等人实验二，基于标准化后的向量计算 1,200 个句对的逐维度绝对差值 $$\vert{}\tilde{v}(S_1) - \tilde{v}(S_2)\vert{}$$，直接送入分类器。   
2. 20 折联合交叉验证（4 折跨句法 $$\times$$ 5 折跨词汇）：
  - 轮流留出 1 种句型（AS / CS / PS / CO）与 1 折刺激组（10 套词表），共 $4 \times 5 = 20$ 次切分；
  - 每次切分用 40 套训练词表的 3 种句型（480 对）训练，在剩余 10 套未见词表 + 含第 4 种未见句型的配对（120 对）上测试；
  - 无论训练集还是测试集，每次切分内部均天然包含“1 类同向映射组合 + 2 类反向映射组合”，直接复用 2.0 : 1.0 的 sample_weight 即可保持四格完全均衡。
3. 公平正则化分类器：对 336 个注意力头（128 维）与 28 层完整残差流（1536 维）统一使用带内层交叉验证搜索正则化系数 $$C$$ 的 L2 逻辑回归（LogisticRegressionCV），避免 1536 维残差流因维度高于训练样本数（$$1536 > 480$$）而被不公平过拟合打压。
