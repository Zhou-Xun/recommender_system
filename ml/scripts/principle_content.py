"""Detailed step-by-step principle content for teaching pages."""

from __future__ import annotations

CHAPTER = dict  # step, title, body, diagram (optional mermaid)

PRINCIPLES: dict[str, dict] = {
    "funksvd": {
        "overview": "FunkSVD 是 Netflix Prize 时代的矩阵分解标准做法：不为缺失评分填假值，只在真实观测到的 (u,i,r) 上用 SGD 学习用户/物品隐向量，用内积预测偏好。",
        "architecture_diagram": """flowchart TB
  subgraph data [稀疏评分矩阵 R]
    obs["已知评分 (u,i,r)"]
  end
  subgraph params [待学习参数]
    mu["全局均值 μ"]
    bu["用户偏置 b_u"]
    bi["物品偏置 b_i"]
    pu["用户隐向量 p_u ∈ R^k"]
    qi["物品隐向量 q_i ∈ R^k"]
  end
  obs --> pred["ŷ = μ + b_u + b_i + p_u·q_i"]
  mu --> pred
  bu --> pred
  bi --> pred
  pu --> pred
  qi --> pred
  pred --> loss["只在已知格子上算平方误差 + L2"]
  loss --> sgd["SGD 更新 p_u, q_i, b_u, b_i"]""",
        "chapters": [
            {
                "step": 1,
                "title": "协同过滤缺什么",
                "body": "UserCF / ItemCF 能推荐，但每个用户只是一长串历史评分，物品也只是「被谁评过几分」——没有紧凑的「品味画像」。当用户和电影上百万时，相似度矩阵存不下，也解释不了「为什么喜欢」。\n\n矩阵分解的核心假设：每个用户、每部电影都可以用一个 k 维向量表示（k 通常 20–100）。向量的每一维不对应人工标签，而是模型自己学出来的潜在因子——可能对应「动作偏好」「年代口味」等，也可能混合了多种因素。用户与电影的匹配度 = 两个向量在潜空间里的对齐程度。",
                "diagram": """flowchart LR
  cf["UserCF: 找相似邻居"] --> limit["无紧凑表示 / 难扩展"]
  mf["MF: 每用户/物品 k 维向量"] --> dot["内积 = 偏好强度"]""",
            },
            {
                "step": 2,
                "title": "矩阵如何被分解",
                "body": "把评分矩阵 R（n_users × n_items）近似为两个瘦矩阵的乘积：R ≈ P Q^T。P 的每一行 p_u 是用户 u 的隐向量，Q 的每一行 q_i 是物品 i 的隐向量。预测用户 u 对物品 i 的评分就是 p_u 与 q_i 的内积。\n\n关键：我们从不构造完整的稠密 R。MovieLens 1M 约有 100 万条评分，矩阵却有 2300 多万格——96% 以上是空的。FunkSVD 只在这些真实观测到的格子上拟合，不为空白格编造数值。这正是它与传统 SVD 的根本区别。",
                "latex": {
                    "title": "低秩分解",
                    "latex": r"R \approx P Q^\top,\quad P\in\mathbb{R}^{|U|\times k},\; Q\in\mathbb{R}^{|I|\times k}",
                    "explanation": "P 的行是用户隐向量，Q 的行是物品隐向量；k 远小于用户数或物品数。",
                },
            },
            {
                "step": 3,
                "title": "偏置项：手松的用户与口碑片",
                "body": "只用内积会逼隐向量同时解释两件事：① 这个人是不是「手松」（什么都打高分）；② 这部电影本身口碑好不好。偏置项把这两部分剥离出去：\n\n· μ：全站平均分（MovieLens 约 3.5）\n· b_u：用户 u 相对均值的偏移（老好人打高分 → b_u 为正）\n· b_i：物品 i 相对均值的偏移（神作 → b_i 为正）\n\n隐向量 p_u、q_i 只需捕捉「这个用户与这部电影在口味上是否合拍」，而不是重复承担基准分。",
                "latex": {
                    "title": "预测公式",
                    "latex": r"\hat{r}_{ui}=\mu+b_u+b_i+\mathbf{p}_u^\top\mathbf{q}_i",
                    "explanation": "四项相加：全局基准 + 用户习惯 + 物品水准 + 个性化匹配。",
                },
            },
            {
                "step": 4,
                "title": "损失函数：只在已知格子上优化",
                "body": "训练集 K = {(u,i) | 用户 u 对物品 i 有真实评分 r_ui}。目标是最小化预测误差平方和，并对隐向量加 L2 正则防止过拟合（隐向量维度高、观测稀疏时尤其重要）。\n\n注意：求和只对 K 中的样本，不对缺失位置求和。缺失 ≠ 不喜欢，也不该被当成 0 分去拟合。",
                "latex": {
                    "title": "FunkSVD 目标",
                    "latex": r"\min \sum_{(u,i)\in\mathcal{K}}(r_{ui}-\hat{r}_{ui})^2+\lambda\left(\|\mathbf{p}_u\|^2+\|\mathbf{q}_i\|^2+b_u^2+b_i^2\right)",
                    "explanation": "λ 控制正则强度；只对已知评分集合 K 求和。",
                },
            },
            {
                "step": 5,
                "title": "SGD：一条评分如何更新参数",
                "body": "每轮随机打乱所有已知评分，逐条取出 (u,i,r)。先算预测 ŷ 和误差 e = r − ŷ，再按梯度下降更新。对 p_u 的梯度来自链式法则：∂(e²)/∂p_u = −2e·q_i，加上正则项 2λp_u，得到更新方向 e·q_i − λp_u。\n\n实现细节：更新 q_i 时要先用 p_u 的旧值（代码里 uf = pu[u].copy()），否则两条梯度会互相干扰，这是 SGD 矩阵分解的常用写法。偏置 b_u、b_i 的更新类似，相当于对误差 e 做带正则的一维回归。",
                "diagram": """flowchart TD
  sample["随机取 (u,i,r)"] --> pred["算 ŷ = μ+b_u+b_i+p_u·q_i"]
  pred --> err["误差 e = r − ŷ"]
  err --> upd["更新 p_u, q_i, b_u, b_i"]
  upd --> sample""",
                "code": {
                    "title": "SGD 单步更新（对应 ml/models/funksvd.py）",
                    "language": "python",
                    "file_ref": "ml/models/funksvd.py",
                    "code": """# 对一条已知评分 (u, i, r) 做一步 SGD
pred = (
    global_mean
    + user_bias[u]
    + item_bias[i]
    + np.dot(user_factors[u], item_factors[i])  # 隐向量内积 = 个性化匹配
)
err = r - pred  # 预测误差，正 → 预测偏低，负 → 预测偏高

uf = user_factors[u].copy()  # 更新 q_i 前保存旧的 p_u
user_factors[u] += lr * (err * item_factors[i] - reg * user_factors[u])
item_factors[i] += lr * (err * uf - reg * item_factors[i])
user_bias[u] += lr * (err - reg * user_bias[u])
item_bias[i] += lr * (err - reg * item_bias[i])""",
                },
            },
            {
                "step": 6,
                "title": "训练完成后如何推荐",
                "body": "隐向量学好后，对用户 u 计算所有未看过电影的预测分 ŷ_ui，按分数降序取 Top-N 即为推荐列表。向量化实现时，一次矩阵乘法 user_factors @ item_factors.T 得到全量分数，再加上偏置广播。\n\n本站的 live Demo 即在 MovieLens 1M 子集上训练 FunkSVD，用留一法评估 RMSE / Precision@10。",
                "diagram": """flowchart LR
  train["多 epoch SGD"] --> embed["得到 P, Q, 偏置"]
  embed --> score["对未交互物品打分"]
  score --> topn["Top-N 推荐"]""",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
}

from batch_cf_mf import BATCH_CF_MF
from batch_ctr import BATCH_CTR
from batch_misc import BATCH_MISC
from batch_seq_graph import BATCH_SEQ_GRAPH
from principle_algorithms import PRINCIPLES_EXTRA


def _merge_principles(target: dict, source: dict) -> None:
    for slug, content in source.items():
        if slug in target:
            target[slug] = {**target[slug], **content}
        else:
            target[slug] = content


for _batch in (BATCH_CF_MF, BATCH_CTR, BATCH_SEQ_GRAPH, BATCH_MISC, PRINCIPLES_EXTRA):
    _merge_principles(PRINCIPLES, _batch)


CATEGORY_TEMPLATES: dict[str, list[CHAPTER]] = {
    "matrix-factorization": [
        {"step": 1, "title": "问题定义", "body": "在稀疏评分矩阵中，为每个用户和物品学习低维向量，使得向量内积逼近真实评分或偏好。"},
        {"step": 2, "title": "优化目标", "body": "最小化预测误差，常用 SGD 或 ALS；可加入偏置项与隐式反馈扩展。"},
        {"step": 3, "title": "推理", "body": "对未观测的 (u,i) 计算内积得分并排序推荐。"},
    ],
    "ctr-ranking": [
        {"step": 1, "title": "CTR 问题", "body": "给定用户、物品、上下文特征，预测点击/转化概率。"},
        {"step": 2, "title": "特征与交叉", "body": "离散特征嵌入，线性项捕捉一阶效应，交叉结构（FM/Deep/Cross）捕捉组合效应。"},
        {"step": 3, "title": "训练与评估", "body": "LogLoss + AUC 是工业界标准；注意样本不平衡与校准。"},
    ],
    "sequential": [
        {"step": 1, "title": "序列建模", "body": "把用户按时间排列的行为当作序列，预测下一个交互物品。"},
        {"step": 2, "title": "编码器", "body": "RNN、CNN、Transformer 或注意力机制提取序列模式。"},
        {"step": 3, "title": "目标相关", "body": "排序/CTR 模型常结合候选物品做注意力（如 DIN）。"},
    ],
    "graph": [
        {"step": 1, "title": "图构建", "body": "用户-物品交互构成二部图，可选加入 side information 作为节点特征。"},
        {"step": 2, "title": "消息传递", "body": "GNN 在图上聚合邻居信息，学习结构化协同信号。"},
        {"step": 3, "title": "链接预测", "body": "用节点嵌入内积或 MLP 预测边是否存在。"},
    ],
    "retrieval": [
        {"step": 1, "title": "召回目标", "body": "从百万物品中快速筛出数百候选，要求高召回、低延迟。"},
        {"step": 2, "title": "双塔/向量", "body": "用户与物品分别编码为向量，内积近似偏好。"},
        {"step": 3, "title": "ANN 检索", "body": "离线建索引，在线毫秒级近邻搜索。"},
    ],
    "feature-crossing": [
        {"step": 1, "title": "为什么交叉", "body": "单特征不足以表达组合规律，需要学习 x_i 与 x_j 的交互。"},
        {"step": 2, "title": "从 Poly2 到 FM", "body": "显式 w_ij 参数爆炸；FM 用隐向量分解实现可泛化的二阶交叉。"},
        {"step": 3, "title": "高阶扩展", "body": "FFM 分域、DeepFM/DCN/xDeepFM 用深度或 Cross 网络捕捉高阶交叉。"},
    ],
    "reranking": [
        {"step": 1, "title": "精排之后", "body": "初排列表已按相关分排序，重排引入多样性、新鲜度、探索等业务目标。"},
        {"step": 2, "title": "MMR 等策略", "body": "在相关性与列表内差异度之间做权衡。"},
        {"step": 3, "title": "Bandit", "body": "UCB/Thompson 在利用与探索间平衡，缓解热门偏置。"},
    ],
    "baselines": [
        {"step": 1, "title": "基线作用", "body": "任何复杂模型都应先与 Popular、Random 等基线对比，确认提升真实存在。"},
        {"step": 2, "title": "方法", "body": "Popular 按全局热度；Content-Based 按内容相似；Hybrid 融合多路信号。"},
    ],
    "advanced-topics": [
        {"step": 1, "title": "前沿方向", "body": "知识图谱、多模态、大模型与 Agent 正在扩展传统 ID-based 推荐。"},
        {"step": 2, "title": "与本站关系", "body": "本章侧重原理与架构示意；完整训练需大规模算力与工业数据。"},
    ],
    "neural-cf": [
        {"step": 1, "title": "超越点积", "body": "NCF 用 MLP 替代矩阵分解中的简单内积，学习非线性用户-物品交互。"},
        {"step": 2, "title": "NeuMF 结构", "body": "GMF 保留线性协同信号，MLP 路捕捉非线性，最后融合。"},
    ],
}
