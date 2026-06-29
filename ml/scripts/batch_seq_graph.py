"""Expanded principle content for sequential / graph recommendation algorithms."""

from __future__ import annotations

BATCH_SEQ_GRAPH: dict[str, dict] = {
    "gru4rec": {
        "overview": "GRU4Rec（Hidasi et al., 2016）是会话序列推荐的开创工作：不依赖用户 ID，仅用当前会话内的点击序列，通过 GRU 递推编码兴趣，预测下一物品。面对百万级物品目录，用 Sampled Softmax 或 BPR 替代全库 Softmax，使训练可扩展。",
        "architecture_diagram": """flowchart TB
  subgraph session [匿名会话]
    i1[item_1] --> i2[item_2]
    i2 --> i3[item_3]
  end
  i1 --> emb[Item Embedding]
  i2 --> emb
  i3 --> emb
  emb --> gru[GRU 递推]
  gru --> h[隐状态 h_t]
  h --> score[与全库/采样物品打分]
  score --> next[下一跳预测]""",
        "chapters": [
            {
                "step": 1,
                "title": "Session 推荐：匿名用户的下一跳",
                "body": "电商、新闻 App 中大量用户未登录或 cookie 失效，系统只能看到「当前这一次打开 App 到关闭」之间的行为链，称为 session。Session 推荐的任务是：给定会话内已点击的物品序列 [i₁, i₂, …, iₜ]，预测用户下一步最可能点击 iₜ₊₁。\n\n与需要长期用户画像的个性化推荐不同，GRU4Rec 刻意不建模用户 ID——同一用户不同 session 被当作独立样本。这既是隐私与工程约束下的务实选择，也迫使模型从「局部序列模式」而非「全局口味」中学习信号。",
                "diagram": """flowchart LR
  anon[匿名用户] --> s1[Session A: 鞋→袜→包]
  anon --> s2[Session B: 手机→壳→膜]
  s1 --> pred[预测下一物品]""",
            },
            {
                "step": 2,
                "title": "物品 Embedding 与序列输入",
                "body": "每个物品 ID 映射为 d 维可学习向量 eᵢ ∈ ℝᵈ，与 Word2Vec 中词向量类似。会话序列按时间步 t=1,2,…,T 逐步输入模型；第 t 步的输入是用户刚交互的物品 iₜ 的 embedding。\n\n序列长度在实现中通常截断或 padding 到固定上限 L（如 20–50），过长 session 取最近 L 个行为——近期行为对下一跳预测往往更重要。Embedding 矩阵大小为 |I|×d，|I| 为物品总数，是模型主要参数量之一。",
                "latex": {
                    "title": "物品嵌入",
                    "latex": r"\mathbf{e}_{i_t} = \mathbf{E}[i_t] \in \mathbb{R}^d",
                    "explanation": "E 为物品嵌入查找表，i_t 为第 t 步交互的物品 ID。",
                },
            },
            {
                "step": 3,
                "title": "GRU 编码会话兴趣",
                "body": "GRU（Gated Recurrent Unit）在每一步根据当前物品 embedding 与上一步隐状态 hₜ₋₁ 更新 hₜ。门控机制让模型学会「记住」会话早期的重要兴趣，同时「遗忘」与当前预测无关的噪声点击。\n\n与会话推荐中常用的 mean pooling 不同，GRU 是有序递推的：先点「运动鞋」再点「运动袜」与顺序相反，隐状态轨迹不同。最后一步隐状态 hₜ（或各步隐状态的组合）被视作整个会话的兴趣摘要，用于对候选下一物品打分。",
                "latex": {
                    "title": "GRU 递推",
                    "latex": r"\mathbf{h}_t = \mathrm{GRU}(\mathbf{h}_{t-1}, \mathbf{e}_{i_t})",
                    "explanation": "h₀ 通常初始化为零向量；h_t 汇聚 t 步之前的全部序列信息。",
                },
                "diagram": """flowchart LR
  e1[e_i1] --> gru1[GRU]
  gru1 --> h1[h_1]
  e2[e_i2] --> gru2[GRU]
  h1 --> gru2
  gru2 --> h2[h_2]
  h2 --> ht[h_T 会话表示]""",
            },
            {
                "step": 4,
                "title": "下一物品打分",
                "body": "训练目标是把真实下一物品 iₜ₊₁ 的得分排在其他物品之前。最直接的做法是用 hₜ 与每个物品 embedding 做内积：s(i) = hₜᵀ eᵢ，再对全库做 Softmax 得到 P(i | session)。但物品库可达百万级，每步对全库算 Softmax 不可行。\n\nGRU4Rec 论文提出两种实用替代：① Top-k 采样 Softmax——每步只从「热门物品 + 真实下一物品」中采样 k 个负样本做归一化；② Session-parallel BPR——从会话中构造 (正, 负) 对，优化 hᵀ(e⁺ − e⁻)。两者都把问题从「百万类分类」降为「可采样的排序学习」。",
                "latex": {
                    "title": "内积打分",
                    "latex": r"s(i) = \mathbf{h}_t^\top \mathbf{e}_i",
                    "explanation": "得分越高表示该物品越可能是下一跳；推理时对全库或召回候选排序。",
                },
            },
            {
                "step": 5,
                "title": "Sampled Softmax 与 BPR 损失",
                "body": "Sampled Softmax 在每一步从物品分布 Q(i) 中采样 k 个负样本，只在 {iₜ₊₁} ∪ negatives 上计算归一化概率。采样分布 Q 通常取物品流行度的 0.75 次幂（与 Word2Vec 负采样类似），既覆盖长尾又不过度偏向超热门。\n\nSession-parallel BPR 则从同一会话中滑动窗口：对每个位置 t，正样本为 iₜ₊₁，负样本从未出现在该 session 中的物品随机抽取。损失 −ln σ(s⁺ − s⁻) 鼓励正样本得分高于负样本。实践中 BPR 往往更稳定，Sampled Softmax 更接近生成式建模。",
                "latex": {
                    "title": "BPR 损失",
                    "latex": r"\mathcal{L}_{\mathrm{BPR}} = -\sum_{(s,i^+,i^-)} \ln \sigma\!\left(\mathbf{h}^\top \mathbf{e}_{i^+} - \mathbf{h}^\top \mathbf{e}_{i^-}\right)",
                    "explanation": "s 为会话表示，i⁺ 为真实下一物品，i⁻ 为 session 内未出现的负样本。",
                },
            },
            {
                "step": 6,
                "title": "代码：GRU 一步递推与打分",
                "body": "下面展示 GRU4Rec 的核心计算：逐步摄入物品 embedding，用最后隐状态对候选物品做内积打分。完整训练还需负采样循环与 embedding 更新，此处聚焦前向传播逻辑。",
                "code": {
                    "title": "GRU4Rec 前向传播（教学用）",
                    "language": "python",
                    "code": """import torch
import torch.nn as nn

class GRU4Rec(nn.Module):
    def __init__(self, n_items: int, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, dim, padding_idx=0)
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.hidden = hidden

    def forward(self, item_seq: torch.Tensor) -> torch.Tensor:
        # item_seq: (batch, seq_len) 会话内物品 ID
        x = self.item_emb(item_seq)           # (B, T, dim)
        out, h = self.gru(x)                  # h: (1, B, hidden)
        session_repr = h.squeeze(0)           # (B, hidden)
        return session_repr

    def score_items(self, session_repr, candidate_ids):
        # 内积打分：session_repr @ E[candidates]^T
        cand_emb = self.item_emb(candidate_ids)  # (B, K, dim)
        # 若 hidden != dim，需额外投影层；此处假设已对齐
        return torch.bmm(cand_emb, session_repr.unsqueeze(-1)).squeeze(-1)""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "fpmc": {
        "overview": "FPMC（Factorizing Personalized Markov Chains, Rendle et al., 2010）将矩阵分解捕捉的长期用户偏好，与一阶马尔可夫链捕捉的短期「上一物品→下一物品」转移相结合，且用户、物品、转移三者的参数均低秩分解，可用 SGD 高效训练。",
        "architecture_diagram": """flowchart TB
  u[user u] --> mf[长期 MF 项 u·v_i]
  j[上一物品 j] --> markov[短期马尔可夫项 v_j·w_i]
  mf --> sum((+))
  markov --> sum
  sum --> score[P(i|u,j)]""",
        "chapters": [
            {
                "step": 1,
                "title": "长期偏好与短期转移",
                "body": "用户口味有两层时间尺度：长期稳定偏好（喜欢科幻片、常买母婴用品）和短期会话内转移（买了相机接下来买存储卡）。纯 MF 只建模「用户 u 喜欢物品 i」，忽略顺序；纯马尔可夫链 P(i|j) 只关心「从 j 到 i」，无法区分不同用户的长期差异。\n\nFPMC 的洞察是把两者相加：P(i|u,j) ∝ 长期项 + 短期项。用户 u 决定整体口味方向，上一物品 j 决定局部跳转倾向，候选 i 同时被两项打分。",
                "diagram": """flowchart LR
  long[长期: 用户整体口味] --> fuse[联合打分]
  short[短期: j→i 转移] --> fuse
  fuse --> rank[排序推荐]""",
            },
            {
                "step": 2,
                "title": "矩阵分解：长期个性化",
                "body": "长期项采用标准 MF 形式：u_uᵀ v_i，其中 u_u 是用户 u 的隐向量，v_i 是物品 i 的隐向量。这与 FunkSVD / BPR-MF 的协同信号一致——内积衡量用户与物品在潜空间中的匹配度。\n\n在 FPMC 中，v_i 被两个模块共享：既参与长期用户-物品匹配，又作为马尔可夫链中「上一物品 j」的表示。参数共享减少了总参数量，也让长期与短期信号在同一嵌入空间中可比较。",
                "latex": {
                    "title": "长期项",
                    "latex": r"\mathrm{score}_{\mathrm{long}}(u,i) = \mathbf{u}_u^\top \mathbf{v}_i",
                    "explanation": "u_u、v_i ∈ ℝ^k 为低秩因子，k 通常 20–100。",
                },
            },
            {
                "step": 3,
                "title": "一阶马尔可夫链：短期转移",
                "body": "短期项建模「给定上一物品 j，下一物品是 i 的可能性」。朴素做法是学习完整转移矩阵 T ∈ ℝ^{|I|×|I|}，但 |I|² 参数在百万物品下不可行。\n\nFPMC 不直接存储 T(j,i)，而是再引入物品 i 的第二个隐向量 w_i，用 v_jᵀ w_i 近似转移得分。直觉上：v_j 编码「j 作为上一跳时的出口语义」，w_i 编码「i 作为下一跳时的入口语义」，两者内积衡量转移强度。",
                "latex": {
                    "title": "短期转移项",
                    "latex": r"\mathrm{score}_{\mathrm{short}}(j,i) = \mathbf{v}_j^\top \mathbf{w}_i",
                    "explanation": "v_j 与长期嵌入共享；w_i 为转移专用隐向量。",
                },
            },
            {
                "step": 4,
                "title": "因子化转移与联合打分",
                "body": "FPMC 将长期与短期得分相加（或放入同一指数族）：score(u,i,j) = u_uᵀ v_i + v_jᵀ w_i。三个因子矩阵 U、V、W 均可随机初始化，用 SGD 在 (u, j, i⁺) 三元组上优化 BPR 损失，负样本 i⁻ 从未交互物品中采样。\n\n因子化使转移矩阵隐含秩为 k 的低秩结构：T ≈ V Wᵀ，参数量从 O(|I|²) 降为 O(|I|·k)。这是「因子化马尔可夫链」名称的由来——与因子化 MF 一脉相承。",
                "latex": {
                    "title": "FPMC 联合打分",
                    "latex": r"\hat{x}_{uij} = \mathbf{u}_u^\top \mathbf{v}_i + \mathbf{v}_j^\top \mathbf{w}_i",
                    "explanation": "j 为序列中 i 的前一物品；会话第一个位置可设 j=0 或用特殊 padding。",
                },
                "diagram": """flowchart TB
  U[用户因子 U] --> score
  V[物品因子 V] --> score
  W[转移因子 W] --> score
  score["x_uij = u_u·v_i + v_j·w_i"]""",
            },
            {
                "step": 5,
                "title": "BPR 训练与序列构造",
                "body": "训练数据从用户历史序列构造：对每个用户，按时间排列交互 [i₁, i₂, …, iₙ]，产生样本 (u, j=iₜ, i⁺=iₜ₊₁)。BPR 目标最大化正样本得分高于负样本：−ln σ(x̂_{u,i⁺,j} − x̂_{u,i⁻,j})。\n\n与 GRU4Rec 的神经网络递推不同，FPMC 是浅层双线性模型，训练快、可解释性强，但无法捕捉超过一阶的长程依赖——更早的物品只通过 MF 长期项间接影响，不进入马尔可夫转移。",
                "latex": {
                    "title": "FPMC-BPR",
                    "latex": r"\max \sum_{(u,j,i^+,i^-)} \ln \sigma\!\left(\hat{x}_{ui^+j} - \hat{x}_{ui^-j}\right)",
                    "explanation": "对每个 (u,j) 对，i⁺ 为真实下一物品，i⁻ 为随机负样本。",
                },
            },
            {
                "step": 6,
                "title": "与后续序列模型的关系",
                "body": "FPMC 是深度学习序列推荐（GRU4Rec、SASRec）之前的重要里程碑：它首次在统一框架下显式分离长期与短期信号，并用因子化控制复杂度。其局限也催生了后续工作——高阶马尔可夫、RNN/Transformer 编码任意长历史、以及会话图模型 SR-GNN。\n\n理解 FPMC 有助于阅读工业界「多路召回」设计：一路 MF 召回长期偏好，一路 I2I/序列召回短期转移，最后在精排层融合——思想与 FPMC 的双项打分异曲同工。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "sasrec": {
        "overview": "SASRec（Self-Attentive Sequential Recommendation, Kang & McAuley, 2018）用单向（因果）Transformer 自注意力建模用户行为序列：每个位置 attend 到其之前所有历史，预测下一物品。相比 RNN 更易并行训练，成为序列推荐领域的经典基线。",
        "architecture_diagram": """flowchart TB
  seq[物品序列] --> emb[Item + Position Embedding]
  emb --> block1[Transformer Block ×L]
  block1 --> mask[因果掩码]
  mask --> h[各位置表示]
  h --> dot[与候选物品点积]
  dot --> next[下一跳概率]""",
        "chapters": [
            {
                "step": 1,
                "title": "序列推荐与 Next-Item 预测",
                "body": "序列推荐把用户历史交互按时间排列为 S = [i₁, i₂, …, iₙ]，目标是估计 P(iₙ₊₁ | S)。与 FPMC 只利用上一物品不同，SASRec 让每个位置都能「看到」之前整段历史，从而捕捉长程依赖（如「先买奶粉→再买尿布→再买湿巾」的育儿链条）。\n\n训练采用 leave-one-out 或滑动窗口：对每个前缀 [i₁,…,iₜ] 预测 iₜ₊₁，一条长度为 n 的序列可产生 n−1 个训练样本，数据利用率高。",
                "diagram": """flowchart LR
  prefix["前缀 i_1..i_t"] --> model[SASRec]
  model --> pred["预测 i_{t+1}"]""",
            },
            {
                "step": 2,
                "title": "Item Embedding 与位置编码",
                "body": "每个物品 ID 映射为 d 维向量，与 NLP Transformer 类似。由于自注意力本身不感知顺序，必须加入位置编码（Positional Encoding）区分「第 1 次点击」与「第 10 次点击」。SASRec 常用可学习的位置 embedding，与物品 embedding 相加后送入 Transformer。\n\n输入矩阵 X ∈ ℝ^{T×d} 的第 t 行为 xₜ = e_{iₜ} + pₜ，其中 pₜ 为第 t 个位置向量。Padding 位置用 mask 屏蔽，不参与注意力计算。",
                "latex": {
                    "title": "输入表示",
                    "latex": r"\mathbf{x}_t = \mathbf{E}_{\mathrm{item}}[i_t] + \mathbf{E}_{\mathrm{pos}}[t]",
                    "explanation": "物品嵌入与位置嵌入逐元素相加，形成序列 token 表示。",
                },
            },
            {
                "step": 3,
                "title": "因果 Self-Attention",
                "body": "标准 Self-Attention 让每个位置 attend 到序列中所有位置，训练时若用未来信息预测过去会泄漏标签。SASRec 使用因果（单向）掩码：位置 t 只能 attend 到位置 1,…,t，不能看到 t+1 及之后。\n\n计算上，Attention(Q,K,V) = softmax(QKᵀ/√d + M)V，其中 M 为上三角 −∞ 掩码矩阵。这使得第 t 个输出表示 hₜ 仅编码 [i₁,…,iₜ] 的信息，恰好用于预测 iₜ₊₁。",
                "latex": {
                    "title": "因果 Self-Attention",
                    "latex": r"\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}} + \mathbf{M}\right)\mathbf{V}",
                    "explanation": r"M_{ij} = -\infty \text{ 当 } j > i$，保证位置 i 不可见未来。",
                },
                "diagram": """flowchart TB
  t1[pos 1] --> attn[Self-Attention]
  t2[pos 2] --> attn
  t3[pos 3] --> attn
  mask[因果掩码 M] --> attn
  attn --> out[各位置上下文表示]""",
            },
            {
                "step": 4,
                "title": "Transformer Block 堆叠",
                "body": "每个 Transformer Block 包含：① 多头因果 Self-Attention + 残差 + LayerNorm；② 逐位置前馈网络（FFN，通常两层 MLP）+ 残差 + LayerNorm。堆叠 L 层（如 L=2）后，感受野覆盖整个可见历史，且比单层 RNN 更易捕捉任意距离的依赖。\n\n与 BERT 不同，SASRec 不用双向注意力——推荐是「用过去预测未来」，因果性必须与任务对齐。层数过深可能过拟合短序列数据，实践中 L=2 往往已足够。",
            },
            {
                "step": 5,
                "title": "训练：交叉熵与负采样",
                "body": "对每个位置 t，用 hₜ 与所有物品 embedding 做内积得 logits，对真实下一物品 iₜ₊₁ 做 Softmax 交叉熵。与 GRU4Rec 一样，全库 Softmax 昂贵，常用 in-batch negatives 或随机采样负样本配合 BPR/交叉熵。\n\n正则化方面，SASRec 对物品 embedding 矩阵做 L2 惩罚，并对注意力权重做 dropout，防止在小数据集上过拟合热门物品。",
                "latex": {
                    "title": "Next-Item 损失",
                    "latex": r"\mathcal{L} = -\sum_{t} \ln \frac{\exp(\mathbf{h}_t^\top \mathbf{e}_{i_{t+1}})}{\sum_{i'} \exp(\mathbf{h}_t^\top \mathbf{e}_{i'})}",
                    "explanation": "h_t 为第 t 位 Transformer 输出；实践中分母只对采样物品求和。",
                },
            },
            {
                "step": 6,
                "title": "推理与评估",
                "body": "推理时输入用户完整历史序列，取最后有效位置的输出 h_T 作为用户当前兴趣表示，与全库物品 embedding 做内积排序（或先召回再精排）。评估常用 Hit@K、NDCG@K、MRR——在留一法测试集上检验真实下一物品是否进入 Top-K。\n\nSASRec 开创了 Transformer 在推荐中的标准范式，后续 BERT4Rec 改为双向 MLM，S³-Rec 等加入自监督预训练，但 SASRec 因其简洁高效仍是必对比基线。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "bert4rec": {
        "overview": "BERT4Rec（Sun et al., 2019）将用户行为序列视为「句子」，用双向 Transformer + 掩码语言模型（MLM）训练：随机遮住部分物品，用左右双向上下文预测被 mask 的物品。推理时在序列末尾放置 [MASK] 预测下一物品，充分利用了双向上下文信息。",
        "architecture_diagram": """flowchart TB
  seq[原始序列] --> mask[随机 Mask]
  mask --> bert[双向 Transformer]
  bert --> pred[预测被 Mask 位置物品]
  pred --> loss[MLM 交叉熵]""",
        "chapters": [
            {
                "step": 1,
                "title": "从单向 SASRec 到双向建模",
                "body": "SASRec 用因果掩码保证训练时不偷看未来，但这也限制了表示学习：位置 t 的表示无法利用 iₜ₊₁, iₜ₊₂ 等后续物品的上下文。在 NLP 中，BERT 通过 MLM 双向预训练取得了巨大成功——能否把同样思路用于推荐序列？\n\nBERT4Rec 的回答是肯定的：训练时随机 mask 序列中 15% 左右的物品，让模型根据未被 mask 的左右邻居预测原物品。被 mask 位置的表示可以同时 attend 到过去和未来，学到更丰富的上下文表征。",
                "diagram": """flowchart LR
  sasrec[SASRec: 只看左侧] --> limit[单向上下文]
  bert4rec[BERT4Rec: MLM 双向] --> rich[左右邻居均可利用]""",
            },
            {
                "step": 2,
                "title": "掩码策略与特殊 Token",
                "body": "遵循 BERT 的 mask 策略：选中位置以 80% 概率替换为 [MASK] token，10% 替换为随机物品，10% 保持不变——防止模型只学会识别 [MASK] 而不学上下文。序列首尾可加 [CLS] 或仅依赖位置编码，物品词汇表扩展 [MASK] 与 padding。\n\n与 NLP 不同，推荐序列中同一物品 ID 可多次出现，且没有固定「句子长度」语义；mask 比例和最大序列长度需按数据集调参，过长序列会显著增加注意力计算量 O(T²)。",
            },
            {
                "step": 3,
                "title": "双向 Transformer 编码",
                "body": "BERT4Rec 的 Transformer 不使用因果掩码，每个位置可 attend 到序列中所有非 padding 位置（双向全连接注意力）。堆叠 L 层后，被 mask 位置 t 的输出向量 hₜ 编码了除自身外的全局序列信息。\n\n输出层对 hₜ 与物品 embedding 矩阵做内积，在全体物品上 Softmax，仅在 mask 位置计算交叉熵损失——非 mask 位置不参与 loss，与 BERT 的 MLM 完全一致。",
                "latex": {
                    "title": "双向注意力",
                    "latex": r"\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V}",
                    "explanation": "无因果掩码 M，每个位置可见全序列（padding 位置除外）。",
                },
            },
            {
                "step": 4,
                "title": "MLM 训练目标",
                "body": "设 M 为被 mask 的位置集合，训练目标最大化：∑_{m∈M} ln P(i_m = i_m* | S̃)，其中 S̃ 为 mask 后的序列，i_m* 为原物品。每个 epoch 随机重新 mask，同一序列产生不同训练样本，相当于数据增强。\n\n相比 SASRec 的 next-item 预测，MLM 在每个序列上产生多个监督信号（每个 mask 位置一个），训练更充分；但推理任务仍是 next-item，存在训练-推理不一致，需要通过末尾 mask 策略弥合。",
                "latex": {
                    "title": "MLM 目标",
                    "latex": r"\max \sum_{m \in \mathcal{M}} \ln P\!\left(i_m = i_m^* \mid \tilde{S}\right)",
                    "explanation": "M 为 mask 位置集合，S̃ 为遮挡后的序列，i_m* 为真实物品 ID。",
                },
            },
            {
                "step": 5,
                "title": "推理：末尾 [MASK] 预测下一物品",
                "body": "推理时将用户历史 [i₁,…,iₙ] 末尾追加一个 [MASK] token，送入训练好的双向 Transformer，取 [MASK] 位置的输出 h_{mask} 与全库物品 embedding 内积排序，得分最高者即为推荐的下一物品。\n\n这一设计巧妙地把 next-item 预测转化为 MLM 填空：模型在训练时已学会「根据上下文填 mask」，推理时把「下一物品」当作需要填空的 mask。实验表明，双向上下文对末位预测尤其有效，但训练成本高于 SASRec。",
                "diagram": """flowchart LR
  hist["i_1, i_2, ..., i_n"] --> append["追加 [MASK]"]
  append --> enc[双向 Transformer]
  enc --> hmask[h_MASK]
  hmask --> rank[全库排序]""",
            },
            {
                "step": 6,
                "title": "与 SASRec 的取舍",
                "body": "BERT4Rec 通常在小中型数据集上略优于 SASRec，因双向 MLM 学到更丰富的物品共现模式；但推理必须跑完整序列注意力，延迟高于单向模型；且 mask 训练与 next-item 推理的 gap 需要仔细处理。\n\n工业界实践中，SASRec 因简单高效更常见；BERT4Rec 适合作为理解「NLP 预训练思想如何迁移到推荐」的教学案例，也启发了后续 CL4SRec、S³-Rec 等对比学习预训练工作。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "din": {
        "overview": "DIN（Deep Interest Network, Zhou et al., 2018）解决 CTR 预估中「用户兴趣表示」的核心难题：历史行为序列长度可变、兴趣多样，不能把历史简单平均成一个固定向量。DIN 提出局部激活单元（Local Activation Unit）：用候选广告 a 去「激活」历史中与之相关的行为，注意力输入为 [h, a, h−a, h⊙a]，得到随候选变化的兴趣向量。",
        "architecture_diagram": """flowchart TB
  subgraph hist [用户历史行为]
    h1[h_1] 
    h2[h_2]
    hk[h_K]
  end
  cand[候选广告 a] --> lau[Local Activation Unit]
  h1 --> lau
  h2 --> lau
  hk --> lau
  lau --> pool["v_U = Σ α_i h_i"]
  pool --> concat[拼接其他特征]
  concat --> mlp[MLP]
  mlp --> ctr[P(click)]""",
        "chapters": [
            {
                "step": 1,
                "title": "固定长度兴趣向量的瓶颈",
                "body": "传统 Deep CTR 模型把用户历史行为 embedding 做 sum/mean pooling，得到一个固定维度的用户兴趣向量 v_U，再与候选物品特征拼接送入 MLP。这隐含假设：用户兴趣可以用一个向量概括，且对所有候选广告相同。\n\n现实中用户兴趣是多峰的：同一用户可能既浏览运动鞋又浏览西装。用一条候选「皮鞋」去预测 CTR 时，应主要关注历史中与皮鞋相关的行为（曾买皮带、皮鞋保养液），而非运动鞋点击。固定 pooling 无法做到「因候选而异」的兴趣提取。",
                "diagram": """flowchart LR
  mean[Mean Pooling] --> fixed[固定兴趣向量]
  fixed --> problem[对所有候选相同]
  din[DIN 局部激活] --> adaptive[随候选变化]""",
            },
            {
                "step": 2,
                "title": "候选相关的注意力动机",
                "body": "DIN 的核心思想是：用户兴趣是候选依赖的（candidate-dependent）。给定候选广告 a，从历史行为 {h₁,…,h_K} 中按与 a 的相关性加权聚合，得到 v_U(a) = ∑ αᵢ(a)·hᵢ。权重 αᵢ 不是全局固定的，而是 a 的函数——这就是「局部激活」：只有与当前候选相关的历史才被强烈激活。\n\n这与 attention 机制在机器翻译中的成功一脉相承，但 DIN 的 query 是候选广告而非解码器状态，且应用于用户行为序列这一推荐特有结构。",
            },
            {
                "step": 3,
                "title": "局部激活单元：[h, a, h−a, h⊙a]",
                "body": "对每个历史行为 hᵢ，Local Activation Unit 接收四元组拼接向量：[hᵢ, a, hᵢ−a, hᵢ⊙a]，送入小型全连接网络（通常 1–2 层）输出标量 eᵢ，再经 softmax 归一化为注意力权重 αᵢ。\n\n四种特征各有含义：hᵢ 与 a 提供原始表示；hᵢ−a 捕捉差异（「行为与候选有多不同」）；hᵢ⊙a 捕捉相似性（逐维共现强度）。比仅用 hᵢᵀa 点积表达力更强，且 MLP 可学习非线性相关模式。注意 DIN 原文中 eᵢ 不经 softmax 而直接加权（activation 权重），实践中 softmax 也常见。",
                "latex": {
                    "title": "局部激活权重",
                    "latex": r"\alpha_i = \frac{\exp(\mathrm{MLP}([\mathbf{h}_i, \mathbf{a}, \mathbf{h}_i-\mathbf{a}, \mathbf{h}_i \odot \mathbf{a}]))}{\sum_j \exp(\mathrm{MLP}(\cdots))}",
                    "explanation": "[·] 表示拼接；⊙ 为逐元素积；MLP 输出标量注意力 logit。",
                },
            },
            {
                "step": 4,
                "title": "加权聚合兴趣向量",
                "body": "兴趣表示 v_U = ∑ᵢ αᵢ · hᵢ，维度与单个行为 embedding 相同，但内容随候选 a 变化。对候选「运动鞋」，运动鞋相关历史权重大；换成「西装」候选，同一用户的历史权重分布完全不同——实现了一对多兴趣的紧凑表达。\n\n序列过长时（上千次点击），可对权重做 top-k 截断或分桶，工业实现还需考虑在线延迟：每个候选都要重算注意力，因此 DIN 常用于精排阶段而非召回。",
                "latex": {
                    "title": "兴趣聚合",
                    "latex": r"\mathbf{v}_U(\mathbf{a}) = \sum_{i=1}^{K} \alpha_i(\mathbf{a}) \cdot \mathbf{h}_i",
                    "explanation": "v_U 是候选 a 的函数；K 为历史行为长度（padding 位置权重为 0）。",
                },
            },
            {
                "step": 5,
                "title": "与 MLP 联合预测 CTR",
                "body": "v_U(a) 与用户画像、候选广告特征、上下文特征（时段、设备）等拼接，送入多层全连接网络，输出 sigmoid 点击概率。Wide 部分可保留一阶记忆特征，Deep 部分由 DIN 提供目标感知的兴趣表示。\n\n训练用二元交叉熵，负样本为曝光未点击；需注意样本偏差（只观察到曝光物品的标签）。DIN 在阿里巴巴 display 广告数据集上显著优于固定 pooling 的 Deep 模型，成为工业界注意力 CTR 的标杆。",
                "diagram": """flowchart LR
  vu[兴趣向量 v_U] --> concat[特征拼接]
  other[用户/上下文/候选] --> concat
  concat --> mlp[Deep MLP]
  mlp --> pctr[P(click)]""",
            },
            {
                "step": 6,
                "title": "代码：局部激活单元",
                "body": "下面实现 DIN 的核心：对每条历史行为计算与候选的四元组特征，过小 MLP 得注意力权重，加权求和得到兴趣向量。",
                "code": {
                    "title": "DIN Local Activation Unit（教学用）",
                    "language": "python",
                    "code": """import torch
import torch.nn as nn

class LocalActivationUnit(nn.Module):
    def __init__(self, emb_dim: int, hidden: int = 64):
        super().__init__()
        # 输入: [h, a, h-a, h*a] -> 4 * emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, hidden),
            nn.PReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, history: torch.Tensor, candidate: torch.Tensor):
        # history: (B, K, D), candidate: (B, D)
        a = candidate.unsqueeze(1).expand_as(history)  # (B, K, D)
        diff = history - a
        prod = history * a
        x = torch.cat([history, a, diff, prod], dim=-1)  # (B, K, 4D)
        logits = self.mlp(x).squeeze(-1)                  # (B, K)
        alpha = torch.softmax(logits, dim=-1)
        interest = torch.sum(alpha.unsqueeze(-1) * history, dim=1)  # (B, D)
        return interest, alpha

# 使用示例
# lau = LocalActivationUnit(emb_dim=32)
# interest, weights = lau(history_emb, cand_emb)""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "dien": {
        "overview": "DIEN（Deep Interest Evolution Network, Zhou et al., 2019）在 DIN 基础上进一步建模兴趣如何随时间演化：先用 GRU 提取兴趣状态序列，再用 AUGRU（Attention-based GRU）在候选相关门控下演化兴趣，抑制与当前候选无关的历史对演化轨迹的干扰。",
        "architecture_diagram": """flowchart TB
  beh[行为序列] --> ie[Interest Extractor GRU]
  ie --> states[兴趣状态序列]
  cand[候选广告] --> attn[注意力得分]
  states --> aue[Interest Evolving AUGRU]
  attn --> aue
  aue --> final[最终兴趣状态]
  final --> mlp[CTR MLP]""",
        "chapters": [
            {
                "step": 1,
                "title": "DIN 的局限：缺少兴趣演化",
                "body": "DIN 用注意力从静态历史 embedding 中抽取与候选相关的兴趣，但历史行为本身被当作独立向量，未建模「兴趣如何随行为序列演变」。例如用户先浏览入门相机、再浏览进阶镜头、最后浏览专业三脚架，兴趣从「入门」向「专业」演化——这种时序动态对预测「是否点击高端器材广告」至关重要。\n\nDIEN 提出两阶段结构：Interest Extraction 用 GRU 把行为序列编码为兴趣状态轨迹；Interest Evolution 用 AUGRU 在候选引导下演化该轨迹，得到与当前预测任务对齐的最终兴趣表示。",
                "diagram": """flowchart LR
  din[DIN: 静态加权历史] --> gap[无演化建模]
  dien[DIEN: GRU + AUGRU] --> evolve[兴趣随序列演化]""",
            },
            {
                "step": 2,
                "title": "Interest Extractor：兴趣提取 GRU",
                "body": "第一层 GRU 逐步摄入用户行为 embedding 序列 [e₁, e₂, …, e_K]，产生隐状态序列 [h₁, h₂, …, h_K]，每个 hₜ 表示「看到前 t 个行为后的兴趣状态」。与 GRU4Rec 类似，但这是 CTR 场景下的用户长期行为序列（跨 session），而非单次会话。\n\n提取出的状态序列保留了时序信息，为后续演化模块提供输入。若仅用 DIN 式 attention 跳过 GRU，会丢失「兴趣逐步加深或转移」的轨迹信息。",
                "latex": {
                    "title": "兴趣提取",
                    "latex": r"\mathbf{h}_t = \mathrm{GRU}(\mathbf{h}_{t-1}, \mathbf{e}_t), \quad t=1,\ldots,K",
                    "explanation": "h_t 为第 t 步后的兴趣状态，e_t 为第 t 个行为的 embedding。",
                },
            },
            {
                "step": 3,
                "title": "Interest Evolving：AUGRU",
                "body": "标准 GRU 在演化兴趣时，对所有历史状态一视同仁地更新。AUGRU（Attention-based GRU）引入候选相关的注意力门 aₜ：更新公式 h'ₜ = (1−aₜ)⊙h'ₜ₋₁ + aₜ⊙hₜ，其中 aₜ 由候选广告与第 t 步状态的局部激活单元输出，取值在 [0,1]。\n\n当 aₜ 接近 0 时，第 t 步兴趣状态被抑制，不进入演化链；aₜ 接近 1 时，该步强烈影响最终兴趣。这使演化轨迹「围绕候选广告」弯曲，而非忠实复现全部历史。",
                "latex": {
                    "title": "AUGRU 更新",
                    "latex": r"\mathbf{h}_t' = (1 - a_t) \odot \mathbf{h}_{t-1}' + a_t \odot \mathbf{h}_t, \quad a_t = f_{\mathrm{attn}}(\mathbf{h}_t, \mathbf{a})",
                    "explanation": "a_t 为候选 a 相关的标量门控；⊙ 为逐元素积；h_t 来自 Interest Extractor。",
                },
            },
            {
                "step": 4,
                "title": "候选相关门控的细节",
                "body": "注意力得分 aₜ 的计算复用 DIN 的局部激活思想：用 [hₜ, a, hₜ−a, hₜ⊙a] 过小 MLP 得到与候选的相关性，再归一化或经 sigmoid 映射为门控值。与 DIN 的区别在于：DIN 用注意力做 pooling；DIEN 用注意力控制 GRU 演化路径，保留时序结构。\n\n最终兴趣表示取 AUGRU 最后一步输出 h'_K，或与 DIN 式 attention pooling 结合，再与其他特征拼接送入 MLP 预测 CTR。",
                "diagram": """flowchart TB
  ht[h_t 提取状态] --> gate[计算 a_t]
  cand[a 候选] --> gate
  gate --> augru[AUGRU 门控更新]
  hprev[h'_t-1] --> augru
  augru --> hnext[h'_t]""",
            },
            {
                "step": 5,
                "title": "与 DIN 的对比总结",
                "body": "DIN：历史 embedding → 候选注意力 pooling → 兴趣向量（无显式时序演化）。DIEN：历史 embedding → GRU 提取状态序列 → AUGRU 候选门控演化 → 最终兴趣（显式建模演化路径）。\n\nDIEN 参数量与计算量高于 DIN，在行为序列较长、兴趣明显阶段性变化的场景（如电商大件购买决策）收益更大。两者均为阿里巴巴广告团队提出，代表工业 CTR 模型从「特征工程」到「目标感知兴趣建模」的演进。",
            },
            {
                "step": 6,
                "title": "训练与工程注意点",
                "body": "DIEN 与 DIN 共享相同的 CTR 训练目标（logloss）和样本构造；需对极长序列截断并注意 padding mask 在 GRU 与 AUGRU 中的传递。AUGRU 的门控梯度若处理不当可能衰减，实践中常与 LayerNorm、残差连接配合。\n\n后续工作 DSIN（Deep Session Interest Network）将 DIEN 思想推向 session 层级；MIMN 用记忆网络处理超长序列——理解 DIEN 是阅读这些扩展的基础。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "ngcf": {
        "overview": "NGCF（Neural Graph Collaborative Filtering, Wang et al., 2019）在用户-物品二部交互图上执行多层图卷积：每层从邻居聚合嵌入，经特征变换矩阵 W 与 LeakyReLU 非线性后再传播。它将 GNN 与协同过滤深度融合，是理解后续 LightGCN 为何「做减法」的重要对照。",
        "architecture_diagram": """flowchart TB
  graph[用户-物品二部图] --> l1[NGCF Layer 1]
  l1 --> relu1[LeakyReLU + W]
  relu1 --> l2[NGCF Layer 2]
  l2 --> concat[层间拼接/求和]
  concat --> eu[user emb]
  concat --> ei[item emb]
  eu --> dot[内积打分]
  ei --> dot""",
        "chapters": [
            {
                "step": 1,
                "title": "二部图上的协同过滤",
                "body": "推荐数据天然构成二部图：用户节点与物品节点，边表示点击/评分/购买。协同过滤的直觉是「相似用户喜欢相似物品」——在图结构上即：用户应从其交互过的物品节点接收信号，物品应从交互过的用户节点接收信号，多跳传播可捕捉高阶协同（用户 A 与 B 都喜欢物品 X，则 A、B 间接相似）。\n\nNGCF 将这一直觉形式化为可微的图神经网络：初始嵌入为可学习的 ID embedding，通过多层消息传递逐步精炼，最终用内积预测未观测边的存在概率。",
                "diagram": """flowchart LR
  u1[user] --- i1[item]
  u1 --- i2[item]
  u2[user] --- i2
  u2 --- i3[item]""",
            },
            {
                "step": 2,
                "title": "NGCF 消息传递",
                "body": "第 k 层传播包含两条路径：① 自特征变换 W₁ e^{(k−1)}，保留节点自身信息；② 邻居聚合 ∑_{j∈N} (1/√|N_u||N_j|) · W₂ e_j^{(k−1)}，从邻居接收协同信号。用户与物品交替聚合——用户层聚合物品邻居，物品层聚合用户邻居。\n\n对称归一化系数 1/√|N_u||N_j| 防止高度节点主导消息，与 GCN 中的 D^{-1/2}AD^{-1/2} 一致，保证数值稳定。",
                "latex": {
                    "title": "NGCF 传播",
                    "latex": r"\mathbf{e}_u^{(k)} = \mathrm{LeakyReLU}\!\left(\mathbf{W}_1\mathbf{e}_u^{(k-1)} + \sum_{i\in\mathcal{N}_u}\frac{1}{\sqrt{|\mathcal{N}_u||\mathcal{N}_i|}}\mathbf{W}_2\mathbf{e}_i^{(k-1)}\right)",
                    "explanation": "W₁、W₂ 为可学习变换矩阵；物品节点有对称公式，从用户邻居聚合。",
                },
            },
            {
                "step": 3,
                "title": "非线性与特征变换的作用",
                "body": "NGCF 借鉴 GCN 设计，在聚合后加入 LeakyReLU 激活和 W₁、W₂ 线性变换，理论上可学习非线性的高阶协同模式。层间可将各层嵌入拼接（concat）后送入预测层，或像 LightGCN 一样加权求和。\n\n训练目标通常为 BPR：正样本边 (u,i⁺) 得分应高于负样本 (u,i⁻)。嵌入维度 k、层数 L、LeakyReLU 负斜率均为超参；层数过深会导致过平滑（over-smoothing），所有节点嵌入趋于相同。",
            },
            {
                "step": 4,
                "title": "与 LightGCN 的对比",
                "body": "LightGCN 作者系统消融发现：在推荐二部图上，去掉 W₁、W₂ 和 LeakyReLU 后效果反而更好。原因包括：① 推荐任务本质是线性协同过滤的图扩展，非线性引入过拟合；② 特征变换矩阵增大参数量，稀疏图上难训练；③ 自环项 W₁e 可由层间加权求和隐式表达。\n\nNGCF 仍是重要教学案例：它展示了「如何把 GNN 搬到推荐」的完整范式；LightGCN 则证明「更少往往更好」——理解 NGCF 的每一项被移除的理由，比背公式更有价值。",
                "diagram": """flowchart LR
  ngcf[NGCF: W + LeakyReLU] --> heavy[参数多 易过平滑]
  light[LightGCN: 纯聚合] --> better[推荐任务更优]""",
            },
            {
                "step": 5,
                "title": "内积打分与 BPR 训练",
                "body": "经 L 层传播并融合各层嵌入后，得到最终用户表示 e_u 与物品表示 e_i，预测得分 ŷ_{ui} = e_uᵀ e_i。BPR 损失 −ln σ(ŷ_{u,i⁺} − ŷ_{u,i⁻}) 在隐式反馈上优化排序。\n\n推理时无需运行 GNN 消息传递——物品嵌入可离线算好存入索引，在线只需查用户嵌入（或实时传播一次）做内积，适合召回+精排架构中的图协同召回通道。",
                "latex": {
                    "title": "BPR 目标",
                    "latex": r"\max \sum_{(u,i^+,i^-)} \ln \sigma\!\left(\mathbf{e}_u^\top\mathbf{e}_{i^+} - \mathbf{e}_u^\top\mathbf{e}_{i^-}\right)",
                    "explanation": "e_u、e_i 为 NGCF 多层传播后的最终嵌入。",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "lightgcn": {
        "overview": "LightGCN（He et al., 2020）极简图协同过滤：在用户-物品二部图上仅做对称归一化邻域聚合，去掉特征变换与非线性，各层嵌入加权求和后内积打分，用 BPR 训练。论文证明「做减法」在推荐上优于 NGCF 等复杂 GNN。",
        "architecture_diagram": """flowchart TB
  subgraph bipartite [用户-物品二部图]
    u1[user] --- i1[item]
    u1 --- i2[item]
    u2[user] --- i2
  end
  bipartite --> L1[Layer1 邻域聚合]
  L1 --> L2[Layer2 邻域聚合]
  L2 --> Lk[Layer K]
  Lk --> sum[层间加权求和]
  sum --> eu[user emb]
  sum --> ei[item emb]
  eu --> score[内积打分]
  ei --> score""",
        "chapters": [
            {
                "step": 1,
                "title": "推荐即图上的链接预测",
                "body": "协同过滤数据可视为二部图 G = (U ∪ I, E)：用户 u ∈ U 与物品 i ∈ I 之间有边 (u,i) 当且仅当 u 曾交互 i。推荐任务转化为链接预测：对未连边的 (u,i) 预测边存在的概率，按得分排序取 Top-N。\n\n与知识图谱链接预测不同，推荐图无边类型、无丰富节点特征，节点初始表示仅为可学习的 ID embedding。LightGCN 的全部归纳偏置是：「用户嵌入应接近其交互过的物品嵌入，多跳传播扩展这一局部平滑性。」",
                "diagram": """flowchart LR
  interact[历史交互边] --> graph[二部图]
  graph --> predict[预测新边 u-i]""",
            },
            {
                "step": 2,
                "title": "轻量图卷积：邻域传播",
                "body": "LightGCN 第 k 层传播公式极其简洁：e_u^{(k)} = ∑_{i∈N_u} (1/√|N_u||N_i|) e_i^{(k−1)}，物品侧对称。即用户新嵌入等于其邻居物品嵌入的加权平均，无 W 矩阵、无激活函数、无自环显式项。\n\n初始嵌入 e^{(0)} 为可学习 lookup table。每层传播等价于在归一化邻接矩阵上左乘一次：E^{(k)} = A E^{(k−1)}。K 层后，每个节点融合了 K 跳邻域内的协同信息。",
                "latex": {
                    "title": "LightGCN 传播",
                    "latex": r"\mathbf{e}_u^{(k)} = \sum_{i\in\mathcal{N}_u}\frac{1}{\sqrt{|\mathcal{N}_u||\mathcal{N}_i|}}\mathbf{e}_i^{(k-1)}",
                    "explanation": "对称归一化；物品节点从用户邻居对称聚合。",
                },
            },
            {
                "step": 3,
                "title": "为何去掉非线性与特征变换",
                "body": "NGCF 在聚合后加 LeakyReLU 和 W₁、W₂，源于「GNN 需要非线性」的 CV/NLP 经验。LightGCN 消融实验表明：在推荐二部图上，这些组件带来噪声而非信号。原因有三：① 协同过滤本质是低秩线性结构，深度非线性易过拟合稀疏交互；② W 矩阵使参数量翻倍，数据稀疏时难收敛；③ 最终打分仍是内积，中间非线性破坏嵌入空间的几何一致性。\n\n保留纯线性传播，嵌入始终处于同一内积空间，BPR 梯度更稳定，也更易与双塔召回、知识蒸馏等工业流程对接。",
                "diagram": """flowchart TB
  ngcf["NGCF: 聚合 → W → LeakyReLU"] --> drop[移除]
  light["LightGCN: 仅聚合"] --> keep[保留]""",
            },
            {
                "step": 4,
                "title": "层间加权组合",
                "body": "仅使用最后一层嵌入会丢失 0 阶（自身 ID）信息，且深层易过平滑。LightGCN 将各层嵌入加权求和：e_u = ∑_{k=0}^{K} α_k e_u^{(k)}，默认 α_k = 1/(K+1) 均匀权重，也可设为可学习参数。\n\nk=0 层保留原始 ID 嵌入（个性化偏差）；k=1 层捕捉一阶协同（直接交互物品）；k≥2 层捕捉高阶协同（相似用户喜欢的物品）。层数 K 通常取 2–3，过大则各用户嵌入趋同，推荐多样性下降。",
                "latex": {
                    "title": "层组合",
                    "latex": r"\mathbf{e}_u = \sum_{k=0}^{K} \alpha_k \mathbf{e}_u^{(k)}, \quad \mathbf{e}_i = \sum_{k=0}^{K} \alpha_k \mathbf{e}_i^{(k)}",
                    "explanation": "α_k 为层权重，默认均匀 1/(K+1)；K=0 项为初始 ID embedding。",
                },
            },
            {
                "step": 5,
                "title": "BPR 训练与负采样",
                "body": "损失函数采用 BPR：对每个正样本 (u, i⁺)，从未交互物品中采样 i⁻，最大化 ln σ(e_uᵀ e_{i⁺} − e_uᵀ e_{i⁻})。传播过程可微，端到端更新初始 embedding 与层权重 α。\n\n实现技巧：邻接矩阵 A 通常稀疏存储，用 scipy.sparse 或 PyTorch SparseTensor 做消息传递；每个 epoch 全图传播一次，比逐样本 GCN 高效。正则化对 e^{(0)} 做 L2，防止嵌入范数爆炸。",
                "latex": {
                    "title": "BPR 损失",
                    "latex": r"\mathcal{L} = -\sum_{(u,i^+,i^-)} \ln \sigma\!\left(\mathbf{e}_u^\top\mathbf{e}_{i^+} - \mathbf{e}_u^\top\mathbf{e}_{i^-}\right) + \lambda\|\mathbf{E}^{(0)}\|^2",
                    "explanation": "e_u、e_i 为层组合后的最终嵌入；λ 为 L2 系数。",
                },
            },
            {
                "step": 6,
                "title": "代码：稀疏图传播",
                "body": "下面展示 LightGCN 的核心：用归一化邻接矩阵对嵌入做 K 层传播，再层间加权求和。A_norm 为离线预计算的对称归一化稀疏邻接矩阵。",
                "code": {
                    "title": "LightGCN 图传播（教学用）",
                    "language": "python",
                    "code": """import torch

def lightgcn_propagate(emb0: torch.Tensor, a_norm, n_layers: int = 3):
    \"\"\"emb0: (n_nodes, dim) 初始 ID embedding
    a_norm: 稀疏归一化邻接 (n_nodes, n_nodes)
    \"\"\"
    embs = [emb0]
    h = emb0
    for _ in range(n_layers):
        h = torch.sparse.mm(a_norm, h)   # 邻域聚合，无非线性
        embs.append(h)
    # 层间均匀加权求和
    alpha = 1.0 / len(embs)
    final = sum(alpha * e for e in embs)
    return final  # (n_nodes, dim)

def bpr_score(user_emb, pos_item_emb, neg_item_emb):
    pos = (user_emb * pos_item_emb).sum(dim=-1)
    neg = (user_emb * neg_item_emb).sum(dim=-1)
    return -torch.log(torch.sigmoid(pos - neg) + 1e-8).mean()""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "sr-gnn": {
        "overview": "SR-GNN（Session-based Recommendation with GNN, Wu et al., 2019）将会话序列构建为有向图：相邻点击构成边，用 GNN 在图上传播捕捉物品转移结构，再经 attention pooling 得到会话表示，预测下一物品。相比线性 RNN，显式建模「物品间跳转」关系。",
        "architecture_diagram": """flowchart TB
  session[会话序列] --> build[构建会话图]
  build --> gnn[GNN 多层传播]
  gnn --> pool[Attention Session Pooling]
  pool --> sess[会话向量]
  sess --> next[下一物品预测]""",
        "chapters": [
            {
                "step": 1,
                "title": "会话图构建",
                "body": "给定会话序列 [v₁, v₂, …, vₙ]，SR-GNN 构建有向图 G_s：每个唯一物品为一个节点（重复出现共享同一节点）；若 vᵢ 在时序上紧接 vⱼ 出现，则添加有向边 vᵢ → vⱼ，边权可累计共现次数或设为 1。\n\n与把序列当作链式 RNN 输入不同，图结构显式保留「哪些物品之间常相邻跳转」，且同一物品多次出现时节点表示可融合多次上下文。会话图通常很小（节点数 ≤ 序列长度），单图 GNN 计算量可控。",
                "diagram": """flowchart LR
  seq["A→B→C→B→D"] --> graph["节点 A,B,C,D + 有向边"]
  graph --> gnn[GNN]""",
            },
            {
                "step": 2,
                "title": "GNN 节点传播",
                "body": "每个节点初始化为物品 embedding x_i^{(0)} = e_{v_i}。第 l 层 GNN 从入边邻居聚合信息：x_i^{(l)} = σ(W · ∑_{j∈N_in(i)} α_{ji} x_j^{(l−1)})。注意力系数 α_{ji} 由边 (j,i) 两端节点表示经小网络计算，区分不同邻居的重要性。\n\n多层传播后，每个节点的表示融合了其在会话图中的多跳邻域结构，比单独 embedding 更富含「在本 session 内」的局部语义。",
                "latex": {
                    "title": "GNN 聚合",
                    "latex": r"\mathbf{x}_i^{(l)} = \sigma\!\left(\mathbf{W} \sum_{j\in\mathcal{N}_{\mathrm{in}}(i)} \alpha_{ji} \mathbf{x}_j^{(l-1)}\right)",
                    "explanation": "α_{ji} 为边注意力权重；σ 为 sigmoid 或 ReLU。",
                },
            },
            {
                "step": 3,
                "title": "会话级 Attention Pooling",
                "body": "GNN 输出各节点表示 {x₁, x₂, …, x_m}，需汇总会话级向量 s_g。SR-GNN 用 attention pooling：用最后一个点击物品 v_n 的表示作为 query，计算各节点与 query 的相关性 β_i，会话表示 s_g = ∑ β_i x_i。\n\n以末次点击为 query 的动机是：下一物品预测强依赖「刚看过什么」；attention 让与会话末尾相关的节点（含重复出现的末物品）获得更高权重，同时保留图中其他节点的结构信息。",
                "latex": {
                    "title": "会话表示",
                    "latex": r"\mathbf{s}_g = \sum_{i=1}^{m} \beta_i \mathbf{x}_i, \quad \beta_i = \mathrm{softmax}(\mathbf{x}_n^\top \mathbf{W} \mathbf{x}_i)",
                    "explanation": "x_n 为末次点击物品节点表示；β_i 为节点 i 对会话的贡献权重。",
                },
            },
            {
                "step": 4,
                "title": "下一物品预测与训练",
                "body": "会话表示 s_g 与候选物品 embedding 做内积打分，对真实下一物品优化交叉熵或 BPR。每个 session 构成一张独立图，batch 内多图可并行处理（节点数不同时需 padding 或图 batch 工具如 PyG）。\n\nSR-GNN 在 Yoochoose、Diginetica 等会话数据集上优于 GRU4Rec，证明图结构对捕捉「来回跳转」（如 A→B→A→C）比单向 RNN 更自然——重复访问在图中体现为节点自环与多入边。",
                "latex": {
                    "title": "下一物品打分",
                    "latex": r"s(i) = \mathbf{s}_g^\top \mathbf{e}_i",
                    "explanation": "s_g 为会话图 pooling 后的向量；e_i 为候选物品 embedding。",
                },
            },
            {
                "step": 5,
                "title": "与 GRU4Rec / GCSAN 的关系",
                "body": "GRU4Rec 把会话当线性序列，SR-GNN 把会话当图——二者互补。后续 GCSAN 在图上叠加 Self-Attention，TAGNN 引入全局会话图，均延续「会话 = 图」范式。\n\n局限方面：每 session 需现场构图与 GNN 传播，在线延迟高于预计算 embedding 的 RNN；会话极短时图退化为链，优势减弱。工业界常在离线召回阶段用 SR-GNN 类模型，在线仍用轻量 RNN/Transformer 精排。",
                "diagram": """flowchart LR
  gru[GRU4Rec: 线性序列] --> rnn[时序递推]
  srgnn[SR-GNN: 会话图] --> struct[显式转移结构]""",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
}
