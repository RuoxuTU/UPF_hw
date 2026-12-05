# 实验设计：句末表示中的第一提及人物身份解码

> 本文件是完整实验设计与流程（v1），位于 `test/report/`，本版本全部内容（脚本、数据、结果、报告）都放在仓库的 `test/` 目录下，按仓库现有框架组织：`test/src`（脚本）、`test/data`（数据）、`test/results`（结果）、`test/report`（报告）。按 `starter/decor_homework_outline.txt` 的五项任务逐条展开，每一步给出设计考量。
>
> **实验已按本设计执行完毕，全部预测（P1–P4）得到验证。最终结果与解读见 `test/report/report.pdf`（英文，4 页）。**
> 最终报告（英文 2–4 页）将基于本设计撰写，若实验过程中有改动，在此同步更新。

**研究对象**：Qwen2.5-1.5B-Instruct（28 层、隐藏维度 1536、fp32、CPU 4 线程）——与 starter 一致。
不换模型的理由：starter 已在其上跑通；换模型会引入新变量（规模、训练数据、tokenizer），而本作业只要求单模型、单假设、单实验。

---

## 任务一：数据集设计（minimal pairs，反转论元指派）

### 1.1 句子模式

```
NAME VERB NAME .
```

简单陈述句 + 句号。句号是句末 token——任务书明确点名的分析位置（"information about the first-mentioned person is encoded at the final token of the sentence (the period)"）。

### 1.2 名字：8 个单 token 名字，性别平衡

**Alice, Mary, Anna, Emma**（女）＋ **Bob, John, David, Tom**（男）。

| 考量 | 决策依据 |
|---|---|
| 为什么必须是单 token | Qwen 的 BPE 会把 "Sara" 切成 `[50, 5059]` 两个 token，多 token 名字的"身份表示"分散在多个位置，探针目标有歧义；行为检查的 next-token 比较也要求名字是单 token（沿用 starter 的约束） |
| 为什么 8 个 | 8-way 分类，chance = 12.5%。比 starter 的 4 个名字更接近真实词汇丰富度；每折训练样本也更多（每名字每动词作主语 7 次） |
| 为什么性别平衡（4F/4M） | 防止探针走捷径：若女名只有 2 个，探针可能只解码"主语性别"（1 bit 的二分类信息）也能拿到 50% 准确率。8-way 需要 log2(8)=3 bits，性别只贡献 1 bit，平衡后捷径收益被压到最低 |
| 为什么是这几个名字 | 逐一用 tokenizer 验证过是单 token（见下方验证记录）；全部是高频常见英文名，模型的嵌入与表示充分 |

**验证记录**（`tokenizer.encode(name, add_special_tokens=False)`，2026-12-05 实测）：

```
Alice [61686]  Bob [32388]  Mary [41484]  John [13079]
Anna  [56756]  Emma [89074]  David [22286]  Tom  [24732]
```

被排除的候选（多 token）：Sara, Lucy, Julia；被排除的单 token 名字只是为了凑性别平衡和频率最优。

### 1.3 动词：7 个句内单 token 的及物动词

**likes, hates, helps, knows, sees, meets, trusts**。

| 考量 | 决策依据 |
|---|---|
| 为什么要求句内单 token | 所有句子获得严格一致的 token 结构 `[subj, verb, obj, .]`（4 token），位置扫描分析（任务四）可以跨句对齐位置 |
| 为什么包含 likes | starter 的标志动词；v1 曾因其"token 数不齐"被排除，但后续按**句内语境**重新验证（"Alice likes Bob." 整句 tokenize）发现这是测量方法错误：裸动词不带前导空格编码会碎成 2 token（`encode("hates") → [71,973]`），而句内带前导空格的 `Ġhates` 是 1 token。likes 与其他动词在句内完全一致，故纳入 |
| 为什么 7 个 | 留一动词交叉验证（leave-one-verb-out，LOOVO，7 折）需要足够折数；7 是平衡规模 |
| 为什么是这 7 个 | 全部语义上允许人名宾语（"Alice knows Bob." 自然）；覆盖情感类（likes/hates/helps）与中性/感知类（knows/sees/meets/trusts），避免单个动词的语义特殊性主导结果；全部为高频动词 |

**验证记录**（实测，"Alice \<verb\> Bob." 整句 tokenize，2026-12-05）：全部 7 个动词句内均为 1 token，整句 4 token：
`['Alice', 'Ġlikes', 'ĠBob', '.']`（其余动词同构）

### 1.4 组合方式：全因子

所有有序名字对（8×7 = 56，排除同名对——"Alice hates Alice." 对角色反转无意义）× 7 动词 = **392 句**。

- 为什么全因子而不采样：完全平衡、无随机性——每个名字在每个动词下作主语 7 次、作宾语 7 次，名字与位置完全正交；数据可由代码完全复现（种子仍记录，见下）。
- 每句同时生成其角色反转句（"Alice hates Bob." ↔ "Bob hates Alice."），minimal pair 结构显式存在数据里。

### 1.5 数据存储

`test/data/dataset.json`：`{sentence_id, sentence, subject, object, verb, pair_id}`，由 `test/src/generate_dataset.py` 生成（脚本头记录种子 `SEED=0`、日期、模型、名字/动词列表）。JSON 随仓库提交（小文件），保证评审者可复现。

---

## 任务二：行为检查（在我们自己的数据上）

- 复用 starter `binding_sanity_check.py` 的逻辑（chat template + "Who \<verb\> the other person?" + 两个候选名字 token 的 next-token 概率比较），改写为读取我们的数据集 → `test/src/behavioural_check.py`。
- 392 个问句（每句一个），输出逐项结果 + 总准确率 + 双向最小对通过率 → `test/results/behavioural_check.txt`。
- **预期**：接近满分（starter 在 4 名字 × 3 动词上 100%）。这个检查的目的不是找行为差异，而是确认：模型在我们构造的数据上**行为层面**能区分角色。行为满分意味着表示分析解释的是"行为能力背后的表示"，而不是"模型根本不会这题"。
- 提示词模板与 starter 完全一致，保证与基线可比。

## 任务三：假设与预测

### 假设 H

**在句末（句号）token 的隐藏状态中，第一提及人物（主语）的身份以线性可解码的形式被保留。**

为什么值得做：
1. 因果 LM 要在句末回答 "Who X the other person?"，就必然在句末保留"谁做了什么"的信息——任务书明确提示这是值得的问题。
2. 线性可解码性是"信息存在"的**保守下界**：探针能解出 ⇒ 信息必然存在；探针解不出 ≠ 不存在（可能需非线性读出）。因此一个正结果是强结论，负结果也是信息量充足的结论（任务书接受负结果）。

### 预测

| 编号 | 预测 | 作用 |
|---|---|---|
| **P1（主）** | 用 6 个动词的句子训练探针，在**留出动词**上测试：8-way 主语解码准确率显著高于 chance（12.5%） | 跨动词泛化排除了"探针背句子/背动词模板"，检验的是抽象的第一提及者身份编码。这是本实验的核心断言 |
| **P2（对照）** | 句末同样可解码宾语（第二提及人物），准确率不低于主语（宾语紧邻句号，传播路径更短） | 若主语、宾语都可解码，说明句末表示保留了双方身份＋语序（56 种角色指派 ≈ 5.8 bits），即"谁是谁"的完整信息 |
| **P3（sanity）** | 在主语 token 位置（位置 0）解码主语 ≈ 100% | 验证探针装置本身有效：若连位置 0 都解不出，说明提取/探针管道有 bug，而不是科学问题 |
| **P4（位置曲线）** | 主语信息在主语 token 处最高，经过动词、宾语后衰减，但到句号处仍高于 chance | P1 的位置维度版本；曲线形状（信息何时进入、是否逐 token 衰减）本身就是发现 |

### 层维度（探索性）

28 层全部探测：浅层编码词面信息、深层编码抽象角色的常见模式是否在句末解码上重现（例：中间层是否出现峰值）。主结果取最后一层，但全层曲线更有信息量。

---

## 任务四：分析实现

### 4.1 隐状态提取 `test/src/extract_hidden_states.py`

- 对 392 句**裸句子**（`add_special_tokens=False`、**不加** chat template）做前向，取全部 28 层、全部 4 个位置的 hidden states。
  - 为什么裸句子：研究的是陈述句本身的表示；QA template 只属于行为检查。在局限部分注明"QA 上下文下的表示"是 fuller study 的对照。
- 存储：`test/data/hidden_states.npz`，shape `[392, 28, 4, 1536]` fp32 ≈ 270 MB。**大文件不进 git**（加入 .gitignore），可由脚本重新生成。
- 耗时估计（本地 CPU 实测）：每句前向约 1 秒/条，全量 392 句可批量（batch）前向，约 5–10 分钟；GPU 服务器更快。后台运行。

### 4.2 探针 `test/src/probe.py`

> 注意：4.1 的 npz 文件命名为 `hidden_states.npz`，本脚本默认读取它。

- **分类器**：`sklearn.linear_model.LogisticRegression`（multinomial，lbfgs，`C=1.0` 固定不调参，`max_iter` 加大），输入先过 `StandardScaler`（**只在训练折上 fit**，防止信息泄漏）。
  - 为什么 logistic 回归：探针文献的标准做法（Alain & Bengio 2016；Belinkov 2022），输出准确率可直接与 chance 比较；8 类多分类用 multinomial 损失。
  - 为什么不调 C：避免在测试折上过拟合；把"C 超参扫描"列入 fuller study 的对照。
- **交叉验证：LOOVO（leave-one-verb-out，7 折）**——每折留出一个动词的全部 56 句作测试、其余 6 个动词 336 句训练。训练与测试句子**从不共享动词**，泛化成功才说明编码是抽象身份而非句子级/动词级记忆。这是本实验最关键的检验设计。
- 三个分析：
  - **A（主）**：句末 token（位置 3，句号）→ 主语，28 层全层，LOOVO 7 折。
  - **B（对照）**：句末 token → 宾语，同上。
  - **C（位置扫描）**：4 个位置 × 28 层 → 主语（含位置 0 的 P3 sanity）。
  - 合计 = 7 折 × 28 层 × 7 分析 ≈ 1372 个 fit，可用 `--jobs` 并行，多核机器约 10–20 分钟。
- 输出：`test/results/probe_results.json`（每折、每层、每位置的准确率）+ 两张图（matplotlib）：
  1. 句末解码主语 vs 宾语，per layer，带 chance 线；
  2. 位置扫描热图（层 × 位置）或关键层曲线。
- 统计口径：报告各折准确率与均值 ± 范围，与 chance（12.5%）直观比较；permutation test / bootstrap CI 列入 fuller study（任务书允许小实验只跑主分析）。

### 4.3 为什么不做其他方案（明示的范围决策）

- 表示几何 / RSA：解释上更微妙，但结论强度弱于探针的 chance 比较。
- 注意力/机制分析：规模超出一个假设一个实验。
- 两者都列入 fuller study 的"拟议对照/延伸"。

---

## 任务五：报告与局限

### 报告（英文，2–4 页，`test/report/` 下）

结构：Hypothesis → Data → Behavioural check → Method → Results（两图）→ Interpretation → Limitations & proposed controls → AI-tool statement。

### AI 工具使用说明（任务书要求）

按"用了什么、用来做什么、如何核验输出"三段写。计划内容：Claude Code 用于环境搭建、设计讨论、代码脚手架与调试；核验清单包括——重跑未修改的 starter 脚本（36/36 与预期一致）、人工抽样检查 dataset.json 的平衡性与配对结构、探针 P3 sanity（位置 0 应≈100%，若失败则怀疑管道 bug 而非科学结论）、行为检查输出逐行人工可读。

### 局限与 fuller study 拟议对照（任务书明确要求提出）

1. **全新名字 hold-out**（6 名字训练 → 2 未见名字测试）：检验探针编码的是"具体名字的身份"还是"某个位置槽位"；本分析中所有名字都见过，8-way 必须区分具体名字，但未见名字测试是更强的泛化断言。
2. **结构破坏对照**：乱序句（"Bob Alice hates."）、无动词句（"Alice Bob."）、加词句——排除探针利用词袋/位置统计而非论元结构。
3. **QA 上下文下的表示**（chat template 之后）与裸句对比：行为任务里的表示可能更强地编码角色。
4. **因果性检验**：线性可解码 ≠ 模型实际使用该信息；patch/消融主语位置隐状态后看行为是否翻转。
5. **其他模型**（不同规模/家族的模型）、**更严格统计**（permutation test、bootstrap CI）、C 超参扫描。
6. 每对名字的行为表现与探针难度的相关分析（行为近满分时此分析意义有限，故不做）。

---

## 实验流程（顺序、命令、预计耗时）

| 阶段 | 操作 | 产物 | 耗时 |
|---|---|---|---|
| 0 | 环境：已装 scikit-learn 1.9.1、matplotlib 3.11.2 → 更新 `requirements.txt` / `environment.yml` 精确 pin | 环境文件 | 分钟级 |
| 1 | `python test/src/generate_dataset.py` → 平衡性自检（计数打印）→ 人工核验 | `test/data/dataset.json` | 秒级 |
| 2 | `python test/src/behavioural_check.py`（后台） | `test/results/behavioural_check.txt` | ≈10 min（392 问句，CPU 实测 ~1 s/条） |
| 3 | `python test/src/extract_hidden_states.py`（后台） | `test/data/hidden_states.npz` | ≈5–10 min（CPU）/ GPU 更快 |
| 4 | `python test/src/probe.py --jobs -1`（后台） | `test/results/probe_results.json` + 图 | ≈10–20 min（多核）/ GPU 服务器更快 |
| 5 | 写报告（含图、AI 声明） | `test/report/report.md`（→PDF） | 半天 |
| 6 | 更新 README（新脚本运行说明）；`test/results/` 文本结果与图提交 | git commit + push | 分钟级 |
| 7 | 复现性自检：删除生成物，从 generation → probe 重跑，比对关键数字 | — | ≈30 min（可与阶段 2–4 并行安排） |

**时间预算**：总计算量约 30–40 分钟（全部后台），代码＋报告 1–2 天，deadline 2026-12-15 之前留足缓冲。

**顺序依赖**：1 → 2、3（可并行）→ 4 → 5；阶段 4 依赖 3。
