"""Deep principle content batch: collaborative filtering + matrix factorization + retrieval."""

from __future__ import annotations

BATCH_CF_MF: dict[str, dict] = {
    "usercf": {
        "overview": "UserCF（基于用户的协同过滤）在 MovieLens 1M 上把 6040 名用户放进同一「品味空间」：先算用户间余弦相似度，再取 Top-K 邻居对未看电影做加权预测。它是理解协同过滤的经典起点，也直接暴露冷启动与 O(n²) 相似度计算的扩展瓶颈。",
        "architecture_diagram": """flowchart TB
  subgraph data [MovieLens 1M]
    R["稀疏 R: 6040×3883, 密度≈4%"]
  end
  subgraph offline [离线]
    R --> cos["行向量余弦相似度"]
    cos --> sim["用户相似度矩阵"]
    sim --> cache["缓存 Top-K 邻居"]
  end
  subgraph online [在线预测]
    u[目标用户 u] --> neigh["取 K 个最相似用户"]
    neigh --> wavg["相似度加权平均邻居评分"]
    wavg --> rank["未看电影排序 Top-N"]
  end
  cache --> neigh""",
        "chapters": [
            {
                "step": 1,
                "title": "从评分矩阵到「找相似的人」",
                "body": "UserCF 的核心假设是：口味相似的用户，对同一部电影会给出接近的评分。MovieLens 1M 约有 100 万条 1–5 星评分，铺成 6040×3883 的矩阵后，96% 以上是空白——用户只评过其中一小部分电影。\n\n把每个用户看作一个 3883 维的稀疏向量（只在他评过的维度上有值），UserCF 要做的第一件事就是度量这些向量有多「像」。这不是比较人口统计学标签，而是直接从行为数据里挖掘协同信号：两个用户若对多部共同看过的电影打分模式一致，就认为他们品味接近。",
                "diagram": """flowchart LR
  rows["R 的每一行 = 一个用户"] --> vec["稀疏评分向量"]
  vec --> idea["方向越一致 → 品味越近"]""",
            },
            {
                "step": 2,
                "title": "余弦相似度：为什么用夹角而不是距离",
                "body": "常用余弦相似度 sim(u,v) = (r_u·r_v) / (‖r_u‖‖r_v‖)，衡量两个评分向量的方向一致性，结果落在 [-1,1]，推荐场景通常只保留正值邻居。\n\n为什么不用欧氏距离？活跃用户评了很多电影，向量模长更大，欧氏距离会被「评分数」主导而非「品味」。余弦只看方向：一个给 4–5 星、另一个给 2–3 星，只要相对高低模式一致，相似度仍然很高。实现时只在共同评过的维度上计算，未评分的 0 不应参与（工业实现会用共现掩码或中心化评分）。",
                "latex": {
                    "title": "余弦相似度",
                    "latex": r"\mathrm{sim}(u,v)=\frac{\sum_{i\in I_{uv}} r_{ui}\,r_{vi}}{\sqrt{\sum_{i\in I_{uv}} r_{ui}^2}\sqrt{\sum_{i\in I_{uv}} r_{vi}^2}}",
                    "explanation": "I_uv 是 u 与 v 共同评过的电影集合；只在共现维度上求点积与范数。",
                },
            },
            {
                "step": 3,
                "title": "Top-K 邻居与加权预测",
                "body": "对目标用户 u，按相似度降序取 K 个邻居（K=5~50 是常见范围）。K 太小预测方差大；K 太大则引入口味不相关的用户，稀释信号。\n\n对 u 未评过的电影 i，用邻居们对 i 的评分做相似度加权平均：相似度越高，邻居意见权重越大。分母取相似度绝对值之和，防止负相关邻居拉偏预测。若没有任何邻居评过 i，则无法预测，该电影不会出现在推荐列表中。",
                "latex": {
                    "title": "加权预测公式",
                    "latex": r"\hat{r}_{ui}=\bar{r}_u+\frac{\sum_{v\in N_K(u)} \mathrm{sim}(u,v)\,(r_{vi}-\bar{r}_v)}{\sum_{v\in N_K(u)}|\mathrm{sim}(u,v)|}",
                    "explanation": "减邻居均值 r̄_v 是均值中心化技巧，减轻「高分党/低分党」系统偏差；简化版可省略偏置项。",
                },
                "diagram": """flowchart LR
  n1["邻居 v₁: sim=0.9, r_v₁i=5"] --> sum["加权求和"]
  n2["邻居 v₂: sim=0.7, r_v₂i=4"] --> sum
  sum --> pred["r̂_ui ≈ 4.6"]""",
            },
            {
                "step": 4,
                "title": "冷启动：新用户与新物品",
                "body": "UserCF 的协同信号完全来自「与其他用户的重叠行为」。新用户只评了 1–2 部电影时，很难找到可靠邻居——共同评过的维度太少，余弦相似度不稳定，预测几乎退化为少数邻居的偶然偏好。\n\n新电影更麻烦：没人评过，任何用户的邻居都无法提供对该片的评分，预测分恒为 0。这就是为什么工业界不会单独部署 UserCF，而是与内容特征、热门召回、矩阵分解等组合。UserCF 适合用户行为丰富、物品_catalog 相对稳定的场景（早期 Netflix、小型社区推荐）。",
            },
            {
                "step": 5,
                "title": "可扩展性：O(n²) 相似度的代价",
                "body": "MovieLens 1M 有 6040 用户，两两相似度约 1800 万对，尚可离线全量计算。但淘宝级 10 亿用户时，用户相似度矩阵无法存储也无法每日重算。\n\n常见工程优化：① 只缓存每个用户的 Top-K 邻居而非全矩阵；② 用局部敏感哈希（LSH）或聚类先缩小候选邻居池；③ 限制相似度计算只在「共同交互足够多」的用户对之间进行。即便如此，UserCF 仍不如 ItemCF 或矩阵分解易于扩展——用户增长比物品快得多，而 UserCF 的相似度维度是用户数。",
                "diagram": """flowchart TD
  naive["朴素: 6040² 对相似度"] --> ok["MovieLens: 可行"]
  naive --> bad["10⁸ 用户: 不可行"]
  bad --> fix["Top-K 截断 / LSH / 采样邻居"]""",
            },
            {
                "step": 6,
                "title": "实现：加权预测核心循环",
                "body": "下面代码展示 UserCF 预测的核心：对单个 (u,i) 找 Top-K 邻居，累加 sim×rating。生产环境会预计算 sim 矩阵并向量化，但逻辑与此一致。注意跳过 u 已评过的物品，且只统计邻居确实评过 i 的项。",
                "code": {
                    "title": "UserCF 加权预测（单点）",
                    "language": "python",
                    "code": """import numpy as np

def predict_usercf(user_idx, item_idx, matrix, sim, k=5):
    \"\"\"matrix: (n_users, n_items) 评分矩阵; sim: 用户余弦相似度\"\"\"
    if matrix[user_idx, item_idx] > 0:
        return matrix[user_idx, item_idx]  # 已评过，无需预测

    sim_row = sim[user_idx].copy()
    sim_row[user_idx] = 0.0  # 排除自身
    neighbors = np.argpartition(-sim_row, min(k, len(sim_row) - 1))[:k]

    num, den = 0.0, 0.0
    for v in neighbors:
        r_vi = matrix[v, item_idx]
        if r_vi > 0:  # 邻居评过这部电影
            s = sim_row[v]
            num += s * r_vi
            den += abs(s)
    return num / den if den > 0 else 0.0

# MovieLens 1M 典型设置: k=5~20, 相似度可离线 _cosine_sim_matrix(matrix)""",
                    "file_ref": "ml/models/usercf.py",
                },
            },
        ],
        "formulas": [
            {
                "title": "余弦相似度",
                "latex": r"\mathrm{sim}(u,v)=\frac{\mathbf{r}_u\cdot\mathbf{r}_v}{\|\mathbf{r}_u\|\,\|\mathbf{r}_v\|}",
                "explanation": "用户评分向量的夹角余弦，[0,1] 表示正相关品味。",
            },
            {
                "title": "加权预测",
                "latex": r"\hat{r}_{ui}=\frac{\sum_{v\in N_K(u)} \mathrm{sim}(u,v)\,r_{vi}}{\sum_{v\in N_K(u)}|\mathrm{sim}(u,v)|}",
                "explanation": "邻居评分的相似度加权平均。",
            },
        ],
        "mermaid_flow": None,
    },
    "itemcf": {
        "overview": "ItemCF（基于物品的协同过滤）把相似度计算从「用户-用户」转到「物品-物品」：在 MovieLens 上比较 3883 部电影的评分列向量，找出「被同一批用户喜欢」的邻居电影。Amazon「购买此商品的顾客也购买了」即 ItemCF 的经典产品形态——物品数远小于用户数时，相似度矩阵更小、更稳定、可离线预计算。",
        "architecture_diagram": """flowchart TB
  subgraph matrix [评分矩阵 R]
    cols["列 = 电影, 行 = 用户"]
  end
  cols --> item_sim["物品-物品余弦相似度"]
  item_sim --> W["相似度矩阵 W, 3883×3883"]
  W --> offline["离线预计算 + 每日增量"]
  subgraph online [在线]
    hist["用户历史高分电影"] --> nb["每部历史的 Top-K 相似片"]
    nb --> agg["按相似度加权聚合"]
    agg --> rec["推荐未看过候选"]
  end
  offline --> nb""",
        "chapters": [
            {
                "step": 1,
                "title": "横着比用户，竖着比物品",
                "body": "UserCF 问：「谁跟我品味像？」ItemCF 问：「跟我看过的电影像的电影有哪些？」矩阵 R 的每一列是物品 i 在所有用户上的评分向量，两列的余弦相似度 sim(i,j) 高，说明 i 和 j 经常被同一批用户以相似强度评价。\n\n这种「共现」信号不依赖物品内容标签，纯从行为中发现关联：《盗梦空间》和《星际穿越》可能因 Nolan 粉丝群重叠而相似，即使类型标签不完全相同。",
                "diagram": """flowchart LR
  usercf["UserCF: 行向量相似"] --> swap["转置视角"]
  swap --> itemcf["ItemCF: 列向量相似"]""",
            },
            {
                "step": 2,
                "title": "物品相似度的计算与归一化",
                "body": "对物品 i、j，取同时评过两者的用户集合 I_ij，用余弦或调整余弦（减去用户均值）计算列向量相似度。MovieLens 中一部热门片可能与很多片都有弱相似度，实践中常对热门物品做惩罚（如 Amazon 的 IUF 逆用户频率），避免推荐结果总绕著几部大片打转。\n\n相似度矩阵 W 是对称的，可离线算好存盘。3883² ≈ 1500 万对，比 6040² 用户相似度更小；电商场景物品百万、用户亿级时，ItemCF 的存储优势更明显。",
                "latex": {
                    "title": "物品余弦相似度",
                    "latex": r"\mathrm{sim}(i,j)=\frac{\sum_{u\in U_{ij}} r_{ui}\,r_{uj}}{\sqrt{\sum_{u\in U_{ij}} r_{ui}^2}\sqrt{\sum_{u\in U_{ij}} r_{uj}^2}}",
                    "explanation": "U_ij 为同时评过 i 和 j 的用户集合。",
                },
            },
            {
                "step": 3,
                "title": "用历史物品预测新候选",
                "body": "用户 u 对物品 i 的预测分，来自 u 已评过的电影集合 I_u 中与 i 最相似的 Top-K 个邻居 j：用 u 对 j 的评分乘以 sim(i,j) 加权求和。已评过的 i 不再推荐（预测时排除 I_u）。\n\n解释性天然强：「因为你给《肖申克的救赎》打了 5 星，而看过该片的人也常给《阿甘正传》高分」。这种一句话解释在电商和流媒体产品里极有价值。",
                "latex": {
                    "title": "ItemCF 预测",
                    "latex": r"\hat{r}_{ui}=\frac{\sum_{j\in N_K(i)\cap I_u} \mathrm{sim}(i,j)\,r_{uj}}{\sum_{j\in N_K(i)\cap I_u}|\mathrm{sim}(i,j)|}",
                    "explanation": "N_K(i) 是与 i 最相似的 K 个物品；只取 u 评过的那些做加权。",
                },
            },
            {
                "step": 4,
                "title": "为什么 Amazon 更偏爱 ItemCF",
                "body": "① 物品数 << 用户数：相似度矩阵 W 的规模和更新成本可控，可每晚全量重算。② 物品相似度更稳定：用户兴趣漂移快，但「键盘与鼠标常一起买」这类关联数月有效。③ 在线计算快：用户历史通常只有几十到几百个物品，查表加权即可，无需实时找邻居用户。④ 可解释：产品页展示「买了又买」链路，UserCF 难以对应到具体商品关系。\n\nUserCF 在社交网络、小众社区（用户互动密集）仍有价值；大规模电商、视频召回 Stage-1 更常见 ItemCF 或其矩阵分解升级版。",
                "diagram": """flowchart TB
  amazon["Amazon: 商品数 ~10⁶"] --> itemcf["ItemCF 矩阵可离线维护"]
  netflix["早期 Netflix: 用户评电影"] --> either["UserCF / ItemCF 均可"]
  itemcf --> stable["物品关系更稳定"]
  usercf --> drift["用户口味变化快"]""",
            },
            {
                "step": 5,
                "title": "与 UserCF 的对比与选型",
                "body": "UserCF 发现「小众口味圈子」——两个冷门片爱好者相遇需要用户侧相似度。ItemCF 发现「物品关联规则」，对头部用户和长尾物品都较稳健。\n\n冷启动：新用户对 ItemCF 稍友好（只要有几次点击就能触发物品链），新物品仍需要被一些人交互后才能进入相似度图。两者都不处理纯新用户/新物品，需结合内容或热门策略。\n\n扩展性：ItemCF 相似度矩阵随物品数增长，电商 SKU 虽多但可剪枝 Top-K；UserCF 随用户增长更快失控。",
            },
            {
                "step": 6,
                "title": "实现：基于物品相似度的预测",
                "body": "ItemCF 在线阶段对用户 u 的每个未交互物品 i，从 u 的历史里找与 i 最相似的 K 个物品做加权。fit 阶段对 R^T 做行余弦得到物品相似度矩阵。",
                "code": {
                    "title": "ItemCF 加权预测",
                    "language": "python",
                    "code": """import numpy as np

def predict_itemcf(user_idx, item_idx, matrix, item_sim, k=5):
    \"\"\"item_sim[i,j] = 物品 i 与 j 的余弦相似度; matrix 形状 (users, items)\"\"\"
    rated = np.where(matrix[user_idx] > 0)[0]
    if item_idx in rated:
        return matrix[user_idx, item_idx]

    # 在用户已评过的电影中，找与 item_idx 最相似的 top-k
    sims = item_sim[item_idx, rated]
    if len(rated) == 0:
        return 0.0
    top_local = np.argpartition(-sims, min(k, len(rated) - 1))[:k]
    neighbors = rated[top_local]

    num, den = 0.0, 0.0
    for j in neighbors:
        s = item_sim[item_idx, j]
        num += s * matrix[user_idx, j]
        den += abs(s)
    return num / den if den > 0 else 0.0

# fit: item_sim = cosine_sim_matrix(matrix.T)  # 对列做行余弦""",
                    "file_ref": "ml/models/itemcf.py",
                },
            },
        ],
        "formulas": [
            {
                "title": "物品相似度",
                "latex": r"\mathrm{sim}(i,j)=\frac{\mathbf{r}_i\cdot\mathbf{r}_j}{\|\mathbf{r}_i\|\,\|\mathbf{r}_j\|}",
                "explanation": "列向量表示物品，在用户维度上算余弦。",
            },
            {
                "title": "ItemCF 预测",
                "latex": r"\hat{r}_{ui}=\frac{\sum_{j\in N_K(i)\cap I_u} \mathrm{sim}(i,j)\,r_{uj}}{\sum_{j\in N_K(i)\cap I_u}|\mathrm{sim}(i,j)|}",
                "explanation": "用历史高分物品的相似邻居推断新物品偏好。",
            },
        ],
        "mermaid_flow": None,
    },
    "svd-plus-plus": {
        "overview": "SVD++（Koren, 2008）在 FunkSVD 的显式评分分解上，把用户所有交互过的物品（含未打分的隐式反馈）编码进用户表示：p_u 加上 |N(u)|^{-1/2} Σ y_j。在 Netflix Prize 时代，它在显式评分预测上显著优于纯 FunkSVD，是理解「显式+隐式联合建模」的里程碑。",
        "architecture_diagram": """flowchart TB
  subgraph explicit [显式信号]
    rui["评分 r_ui"]
    pu["p_u 用户因子"]
    qi["q_i 物品因子"]
    bu["偏置 b_u, b_i, μ"]
  end
  subgraph implicit [隐式信号 N u]
    Nu["N(u): u 评过分的所有物品"]
    yj["每件物品 j 有隐向量 y_j"]
    agg["|N(u)|^{-1/2} Σ y_j"]
  end
  agg --> user_repr["增强用户表示 p_u + agg"]
  pu --> user_repr
  user_repr --> dot["内积 q_i^T ·"]
  qi --> dot
  bu --> pred["r̂_ui"]
  dot --> pred""",
        "chapters": [
            {
                "step": 1,
                "title": "FunkSVD 缺了什么",
                "body": "FunkSVD 用 r̂_ui = μ + b_u + b_i + p_u^T q_i 只在有显式评分的格子上训练。但用户「看过却未评分」的行为同样包含偏好：浏览、加入购物车、看到片名即跳过——这些隐式信号在 MovieLens 里体现为「用户矩阵里出现过的 (u,i) 对」。\n\n纯 FunkSVD 的 p_u 只从有星级的格子学来，对活跃用户的隐式历史利用不足。SVD++ 的动机：让 p_u 吸收「我接触过哪些物品」这一丰富信号，而不只依赖少数几个数字评分。",
                "diagram": """flowchart LR
  funksvd["FunkSVD: 只用星级"] --> gap["忽略大量隐式交互"]
  gap --> svdpp["SVD++: N(u) 修正 p_u"]""",
            },
            {
                "step": 2,
                "title": "隐式集合 N(u) 与 y_j 向量",
                "body": "定义 N(u) 为用户 u 有过交互（评过分、买过、点过）的物品集合。每个物品 j 除 q_j（用于与 u 匹配的主因子）外，再引入辅助隐向量 y_j ∈ R^k，专门刻画「j 作为 u 历史一员」对 u 表示的贡献。\n\n预测时，用户表示从 p_u 扩展为 p_u + |N(u)|^{-1/2} Σ_{j∈N(u)} y_j。归一化因子 |N(u)|^{-1/2} 防止活跃用户因历史过长而向量爆炸，与 Netflix 论文中其他归一化技巧一致。",
                "latex": {
                    "title": "SVD++ 完整预测式",
                    "latex": r"\hat{r}_{ui}=\mu+b_u+b_i+\mathbf{q}_i^\top\!\left(\mathbf{p}_u+|N(u)|^{-\frac{1}{2}}\sum_{j\in N(u)}\mathbf{y}_j\right)",
                    "explanation": "p_u、q_i 是主因子；y_j 是物品 j 对 u 隐式画像的修正项。",
                },
            },
            {
                "step": 3,
                "title": "与 FunkSVD 的参数关系",
                "body": "若令所有 y_j = 0，SVD++ 退化为 FunkSVD。每多一个交互物品 j，就为模型多一组 y_j 参数（k 维），总参数量约为 (|U|+|I|)·k + |I|·k = (|U|+2|I|)·k，比 FunkSVD 多 |I|·k 个隐式因子。\n\n直觉：q_i 回答「物品 i 有什么属性」；y_j 回答「物品 j 出现在用户历史里时，对 u 的口味画像有什么拉动」。同一物品 j 在「被预测的目标」和「出现在 N(u) 里」两种角色下，使用不同向量，分工更细。",
                "latex": {
                    "title": "退化关系",
                    "latex": r"\mathbf{y}_j\equiv\mathbf{0}\;\forall j \;\Rightarrow\; \hat{r}_{ui}=\mu+b_u+b_i+\mathbf{p}_u^\top\mathbf{q}_i",
                    "explanation": "无隐式项时即为标准 FunkSVD。",
                },
            },
            {
                "step": 4,
                "title": "训练：仍只在已知评分上优化",
                "body": "尽管 N(u) 来自全部交互，损失函数仍只在显式评分 (u,i,r_ui) ∈ K 上计算平方误差（加 L2 正则），与 FunkSVD 相同用 SGD 或 ALS 更新 p_u、q_i、b_u、b_i 以及所有 y_j。\n\n一次更新 (u,i) 时，梯度会流经 N(u) 中的每个 y_j——活跃用户的单次更新涉及更多参数，单 epoch 更慢，但通常更少 epoch 即可收敛到更低 RMSE。隐式集合在训练时固定（由训练集交互决定），不预测时动态增长。",
                "latex": {
                    "title": "训练目标",
                    "latex": r"\min_{\Theta}\sum_{(u,i)\in\mathcal{K}}\left(r_{ui}-\hat{r}_{ui}\right)^2+\lambda\|\Theta\|^2",
                    "explanation": "K 为显式评分观测集；Θ 含 p,q,y 及偏置。",
                },
            },
            {
                "step": 5,
                "title": "何时有效、何时被取代",
                "body": "SVD++ 在显式评分预测（RMSE 竞赛）上极强，适合 Netflix、MovieLens 星级数据。现代工业推荐以隐式反馈（点击/观看）为主，排序指标取代 RMSE，BPR、双塔、图模型更常见。\n\n但 SVD++ 的思想——用隐式历史增强用户表示——延续在 DIN（注意力聚合历史）、SASRec（序列建模）等模型中：「用户不只是一个 ID 向量，而是其交互历史的函数」。",
            },
            {
                "step": 6,
                "title": "实现要点",
                "body": "工程实现需预计算每个用户的 N(u) 列表；预测时对 N(u) 中 y_j 求和并归一化，再与 q_i 做点积。批量训练时对活跃用户可做 y_j 梯度累积的 mini-batch 优化。",
                "code": {
                    "title": "SVD++ 预测逻辑（伪代码）",
                    "language": "python",
                    "code": """import numpy as np

def predict_svdpp(u, i, mu, bu, bi, P, Q, Y, implicit_sets):
    \"\"\"P: 用户因子, Q: 物品因子, Y: 隐式 y_j, implicit_sets[u] = N(u)\"\"\"
    Nu = implicit_sets[u]
    if len(Nu) == 0:
        user_vec = P[u]
    else:
        user_vec = P[u] + Y[Nu].sum(axis=0) / np.sqrt(len(Nu))
    return mu + bu[u] + bi[i] + Q[i] @ user_vec

# 训练: 对每条 (u,i,r) 用 SGD 更新 P[u], Q[i], Y[j] for j in N(u), bu[u], bi[i]""",
                },
            },
        ],
        "formulas": [
            {
                "title": "SVD++ 预测",
                "latex": r"\hat{r}_{ui}=\mu+b_u+b_i+\mathbf{q}_i^\top\!\left(\mathbf{p}_u+|N(u)|^{-\frac{1}{2}}\sum_{j\in N(u)}\mathbf{y}_j\right)",
                "explanation": "隐式邻居和修正用户因子。",
            },
            {
                "title": "FunkSVD 特例",
                "latex": r"\hat{r}_{ui}=\mu+b_u+b_i+\mathbf{p}_u^\top\mathbf{q}_i",
                "explanation": "y_j ≡ 0 时退化为 FunkSVD。",
            },
        ],
        "mermaid_flow": None,
    },
    "bpr": {
        "overview": "BPR（Bayesian Personalized Ranking, Rendle et al. 2009）把推荐从「预测星级」转为「排序正确」：对每个用户，交互过的物品应比未交互的得分更高。配合矩阵分解 ŷ_ui = p_u^T q_i 与负采样 SGD，它是隐式反馈时代最经典的 pairwise 学习目标，LightGCN、双塔等模型的训练仍可见其影子。",
        "architecture_diagram": """flowchart LR
  u[user u] --> pos["正样本 i ∈ I_u^+"]
  u --> neg["负样本 j ∉ I_u^+"]
  pos --> score_pos["x̂_ui = p_u·q_i"]
  neg --> score_neg["x̂_uj = p_u·q_j"]
  score_pos --> diff["x̂_ui - x̂_uj"]
  score_neg --> diff
  diff --> sig["-ln σ(·)"]
  sig --> sgd["SGD 更新 p_u, q_i, q_j"]""",
        "chapters": [
            {
                "step": 1,
                "title": "隐式反馈为什么不能做回归",
                "body": "点击、购买、观看完成——这些只有「发生过 / 没发生过」，没有 1–5 星。把未交互当成 0 分、交互当成 1 分做平方误差，会制造海量假负例：用户没看某电影，可能是讨厌，也可能根本不知道它的存在。\n\nBPR 换一个问法：不估计绝对偏好，只学习相对顺序——「u 更偏好 i 而非 j」。这与推荐系统最终要「排序展示」的目标一致，AUC、HitRate 等排序指标也因此更相关。",
            },
            {
                "step": 2,
                "title": "成对偏好与贝叶斯视角",
                "body": "核心假设：若 u 与 i 有交互而与 j 没有，则 u 偏好 i 胜过 j，记作 i >_u j。对所有三元组 (u,i,j) 其中 i 为正、j 为负，希望得分差 x̂_ui − x̂_uj 越大越好。\n\n用 σ 把差值映射为概率 P(i >_u j) = σ(x̂_ui − x̂_uj)，最大化对数似然等价于最小化 BPR 损失。贝叶斯框架提供正则化先验（L2 对应高斯先验），但工程上直接 SGD 即可。",
                "latex": {
                    "title": "BPR 目标",
                    "latex": r"\mathrm{BPR}\text{-}\mathrm{OPT}:\;\max_{\Theta}\sum_{(u,i,j)\in\mathcal{D}_S}\ln\sigma(\hat{x}_{ui}-\hat{x}_{uj})-\lambda\|\Theta\|^2",
                    "explanation": "D_S 为 (用户,正物品,负物品) 三元组采样集；σ 为 sigmoid。",
                },
            },
            {
                "step": 3,
                "title": "矩阵分解 + BPR 打分函数",
                "body": "最常用 x̂_ui = p_u^T q_i，p_u、q_i ∈ R^k 为低秩因子。也可加偏置或非线性 MLP，但线性 MF 已能捕捉主要协同信号。\n\nBPR 不保证 x̂ 可解释为「点击概率」——它只保证相对顺序。与 BCE pointwise（把正样本标 1、负样本标 0）相比，pairwise 对类别不平衡更鲁棒：未交互池远大于正样本，pointwise 易被海量 0 淹没。",
                "latex": {
                    "title": "MF 打分",
                    "latex": r"\hat{x}_{ui}=\mathbf{p}_u^\top\mathbf{q}_i",
                    "explanation": "用户与物品隐向量内积作为偏好强度。",
                },
            },
            {
                "step": 4,
                "title": "负采样：三元组如何构造",
                "body": "对每个正样本 (u,i)，从未交互集合中随机抽 j 构成 (u,i,j)。均匀负采样实现简单，但常抽到「用户本就不感兴趣」的冷门物品，梯度信号弱。改进包括：按流行度采样（难负例）、within-batch 共享负样本、或两阶段 hard negative mining。\n\nMovieLens 隐式版常把评分≥4 视为正，其余为未观测；一个用户可能有数百正例，每正例配 1–5 个负样本，每 epoch 三元组数以百万计。",
                "diagram": """flowchart TD
  pos["正例 i: u 看过"] --> triple["三元组 u,i,j"]
  pool["未交互池"] --> sample["随机抽 j"]
  sample --> triple
  triple --> loss["BPR loss"]""",
            },
            {
                "step": 5,
                "title": "SGD 更新推导",
                "body": "损失 L = −ln σ(x̂_ui − x̂_uj)。令 d = x̂_ui − x̂_uj，则 ∂L/∂d = −(1 − σ(d))。链式法则得 ∂L/∂p_u = −(1−σ(d))(q_i − q_j)，对 q_i、q_j 类似。每步从三元组采样，同时更新三个向量。\n\n学习率通常 0.01–0.05，L2 正则 0.0001–0.01；k=32~64 在大多数数据集足够。训练至 AUC 收敛或早停。",
                "latex": {
                    "title": "BPR 梯度（MF）",
                    "latex": r"\frac{\partial}{\partial\mathbf{p}_u}= -(1-\sigma(\hat{x}_{ui}-\hat{x}_{uj}))(\mathbf{q}_i-\mathbf{q}_j)",
                    "explanation": "q_i 被拉向 p_u，q_j 被推离 p_u。",
                },
            },
            {
                "step": 6,
                "title": "SGD 训练代码片段",
                "body": "下面是最小可运行的 BPR-SGD 单步：从用户正例集抽 i，负采样 j，更新 p_u、q_i、q_j。生产环境用向量化、Adam 和批量负采样加速。",
                "code": {
                    "title": "BPR-MF SGD 单步",
                    "language": "python",
                    "code": """import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def bpr_sgd_step(u, i, j, P, Q, lr=0.01, reg=0.01):
    \"\"\"P: (n_users, k), Q: (n_items, k); 正例 i, 负例 j\"\"\"
    pu, qi, qj = P[u], Q[i], Q[j]
    x_uij = pu @ qi - pu @ qj
    grad_common = (1.0 - sigmoid(x_uij))  # -dL/d(x_ui - x_uj)

    P[u]  += lr * (grad_common * (qi - qj) - reg * pu)
    Q[i]  += lr * (grad_common * pu - reg * qi)
    Q[j]  += lr * (grad_common * (-pu) - reg * qj)

# 每 epoch: for u in users: for i in pos[u]: j = sample_neg(u); bpr_sgd_step(u,i,j,P,Q)""",
                },
            },
        ],
        "formulas": [
            {
                "title": "BPR 损失",
                "latex": r"\mathcal{L}_{\mathrm{BPR}}=-\sum_{(u,i,j)}\ln\sigma(\hat{x}_{ui}-\hat{x}_{uj})+\lambda\|\Theta\|^2",
                "explanation": "最大化正样本得分高于负样本的概率。",
            },
            {
                "title": "MF 打分",
                "latex": r"\hat{x}_{ui}=\mathbf{p}_u^\top\mathbf{q}_i",
                "explanation": "BPR 与矩阵分解的标准结合。",
            },
        ],
        "mermaid_flow": None,
    },
    "neumf": {
        "overview": "NeuMF（Neural Collaborative Filtering, He et al. 2017）用两条并行通路建模用户-物品匹配：GMF 保留矩阵分解式线性协同（逐元素乘），MLP 学习非线性交互。关键设计是 GMF 与 MLP 各用一套独立 Embedding——共享 Embedding 会限制非线性通路表达能力。训练用二元交叉熵（BCE）把隐式反馈当二分类。",
        "architecture_diagram": """flowchart TB
  uid[user id] --> emb_gmf_u[GMF user emb]
  iid[item id] --> emb_gmf_i[GMF item emb]
  uid --> emb_mlp_u[MLP user emb 更大维]
  iid --> emb_mlp_i[MLP item emb 更大维]
  emb_gmf_u --> gmf["Hadamard: p_u ⊙ q_i"]
  emb_gmf_i --> gmf
  emb_mlp_u --> concat["concat"]
  emb_mlp_i --> concat
  concat --> mlp["MLP 层"]
  gmf --> fuse["concat"]
  mlp --> fuse
  fuse --> out["σ(ŷ) BCE 训练"]""",
        "chapters": [
            {
                "step": 1,
                "title": "纯 MF 的表达能力天花板",
                "body": "矩阵分解 ŷ = p_u^T q_i 等价于 GMF 通路里维数为 k 的逐元素乘再求和——本质是双线性、秩至多 k。它无法表达「用户喜欢动作片但讨厌暴力镜头」这类交叉约束：动作与暴力在潜空间里只能线性叠加。\n\n深度学习承诺用 MLP 拟合任意非线性 f(u,i)。但直接把 id embedding 拼接后扔给 MLP，会丢失 MF 多年验证的线性协同信号。NeuMF 的答案：两路并行，各取所长。",
            },
            {
                "step": 2,
                "title": "GMF 通路：广义矩阵分解",
                "body": "GMF 用 p_u^G, q_i^G ∈ R^{k_gmf}，交互为逐元素乘 φ^G = p_u^G ⊙ q_i^G，再经线性层输出 h^G = a_out(w^T φ^G)。若 a_out 为恒等、w 全 1，则退化为标准内积 MF。\n\nHadamard 积让每一维独立缩放，比纯内积多一层 per-dimension 权重，仍保持可解释的「协同因子」结构。GMF 单独训练已优于传统 MF，是 NeuMF 的「记忆」底座。",
                "latex": {
                    "title": "GMF 交互",
                    "latex": r"\phi^{\mathrm{GMF}}=\mathbf{p}_u^G\odot\mathbf{q}_i^G,\quad \hat{y}^{\mathrm{GMF}}=a_{\mathrm{out}}\!\left(\mathbf{w}^\top\phi^{\mathrm{GMF}}\right)",
                    "explanation": "⊙ 为逐元素乘；w 为可学习输出权重。",
                },
            },
            {
                "step": 3,
                "title": "MLP 通路：非线性特征交叉",
                "body": "MLP 通路使用维度通常更大的 p_u^M, q_i^M ∈ R^{k_mlp}，拼接 z_0 = [p_u^M; q_i^M] 后过 L 层全连接 + ReLU：z_l = ReLU(W_l z_{l-1} + b_l)。最后层 h^M = z_L 捕捉高阶非线性模式。\n\nMLP 单独用也能训练，但数据稀疏时易过拟合；与 GMF 融合后，MLP 专注「GMF 残差」里的复杂信号。",
                "diagram": """flowchart LR
  concat["[p_u^M; q_i^M]"] --> fc1["FC + ReLU"]
  fc1 --> fc2["FC + ReLU"]
  fc2 --> hM["h^M 非线性表示"]""",
            },
            {
                "step": 4,
                "title": "为什么 Embedding 必须分开",
                "body": "论文核心消融：若 GMF 与 MLP 共享同一套 embedding，NeuMF 性能显著下降。原因：MF 需要较小 k 的紧凑协同因子；MLP 需要更大维度以展开非线性决策边界。同一向量无法同时服务「低秩双线性」与「高维非线性」两种目标，梯度会互相拉扯。\n\n实践：k_gmf=8~64，k_mlp=32~128 常独立设置；预训练 GMF 权重再初始化 NeuMF 的 GMF 分支可加速收敛（论文 NeuMF-pre 变体）。",
            },
            {
                "step": 5,
                "title": "融合与 BCE 训练",
                "body": "最终 φ = [h^G; h^M] 拼接，ŷ = σ(h^T φ)。隐式反馈下正样本 y=1（交互），负样本 y=0（未交互或采样），损失为二元交叉熵：−[y ln ŷ + (1−y) ln(1−ŷ)]。\n\n负采样比例 1:4 常见；也可用 BPR 排序损失，但原论文 BCE + pointwise 负采样在 MovieLens 上已验证有效。推理时对候选物品批量前向，按 ŷ 排序。",
                "latex": {
                    "title": "NeuMF 输出与 BCE",
                    "latex": r"\hat{y}=\sigma\!\left(\mathbf{h}^\top[\phi^{\mathrm{GMF}};\phi^{\mathrm{MLP}}]\right),\quad \mathcal{L}=-y\ln\hat{y}-(1-y)\ln(1-\hat{y})",
                    "explanation": "σ 为 sigmoid；y∈{0,1} 为隐式标签。",
                },
            },
            {
                "step": 6,
                "title": "与工业双塔的关系",
                "body": "NeuMF 的 MLP 通路是「用户+物品向量拼接后联合变换」——推理时必须对每个 (u,i) 对算一遍，无法拆成独立双塔做 ANN 召回。工业界召回用双塔（内积可分解），精排用类似 NeuMF 的交叉网络（DLRM、DCN）。\n\nNeuMF 的教学价值：理解「线性协同 + 非线性交叉」分路设计，以及 embedding 是否共享对表达力的影响——这些思想贯穿现代排序模型。",
            },
        ],
        "formulas": [
            {
                "title": "GMF",
                "latex": r"\phi^{\mathrm{GMF}}=\mathbf{p}_u^G\odot\mathbf{q}_i^G",
                "explanation": "广义矩阵分解的 Hadamard 交互。",
            },
            {
                "title": "NeuMF 融合",
                "latex": r"\hat{y}=\sigma\!\left(\mathbf{h}^\top[\phi^{\mathrm{GMF}};\phi^{\mathrm{MLP}}]\right)",
                "explanation": "两路表示拼接后单层输出 + sigmoid。",
            },
        ],
        "mermaid_flow": None,
    },
    "two-tower": {
        "overview": "双塔模型把召回拆成两个独立编码器：用户塔 f_u 输出向量 v_u，物品塔 f_i 输出 v_i，匹配分 s(u,i)=v_u^T v_i。物品向量离线入库做 ANN（Faiss/HNSW），在线只算一次用户向量再毫秒级检索百万候选——是 YouTube、Facebook、阿里召回层的标准范式。",
        "architecture_diagram": """flowchart LR
  subgraph user_tower [用户塔 在线]
    uf["用户特征: id/历史/画像"] --> enc_u["MLP / Transformer"]
    enc_u --> vu["v_u ∈ R^d"]
  end
  subgraph item_tower [物品塔 离线]
    itf["物品特征: id/类目/文本"] --> enc_i["MLP"]
    enc_i --> vi["v_i ∈ R^d"]
    vi --> index["向量索引 ANN"]
  end
  vu --> dot["内积 / 余弦"]
  index --> dot
  dot --> topk["Top-K 召回"]""",
        "chapters": [
            {
                "step": 1,
                "title": "召回 vs 精排：为什么需要双塔",
                "body": "精排模型（NeuMF、DeepFM）可对数百候选做复杂交叉，但无法对百万全库逐对打分——延迟爆炸。召回阶段要在 50ms 内从百万物品筛出几百个候选，必须把打分分解成 s(u,i) = f(u)^T g(i)，用户侧算一次、物品侧预计算。\n\n双塔牺牲「用户-物品即时交叉」的表达能力，换取可分解的内积结构与 ANN 检索速度。复杂交叉留给下游精排。",
                "diagram": """flowchart TB
  million["百万物品库"] --> recall["双塔 ANN: 毫秒"]
  recall --> hundreds["数百候选"]
  hundreds --> rank["精排: 复杂模型"]""",
            },
            {
                "step": 2,
                "title": "塔分离与向量索引",
                "body": "训练完成后，物品塔对所有物品批量推理，向量写入 Faiss IVF/HNSW 索引。请求到来时，用户塔根据实时特征（当前点击、query、上下文）算出 v_u，在索引中做 Top-K 近邻搜索（内积或 L2）。\n\n物品向量可日更；用户向量每请求刷新。两塔参数独立，但训练时通过对比损失联合优化，使正样本对在空间中靠近。",
            },
            {
                "step": 3,
                "title": "训练目标：Sampled Softmax 与 BCE",
                "body": "常见做法：把 (u,i) 正样本与 N 个负样本组成多类分类，用 sampled softmax 或 BCE。正样本 label=1，负样本 label=0，优化 v_u 与 v_i 使正对内积最大。\n\n也可沿用 BPR pairwise 损失。关键是负样本要「难」——纯随机负例梯度弱，流行度采样或 hard negative 提升召回质量。",
                "latex": {
                    "title": "双塔打分",
                    "latex": r"s(u,i)=\langle f_u(u),f_i(i)\rangle,\quad f_u:\mathcal{U}\!\to\!\mathbb{R}^d,\; f_i:\mathcal{I}\!\to\!\mathbb{R}^d",
                    "explanation": "两塔映射到同维空间，内积为匹配分。",
                },
            },
            {
                "step": 4,
                "title": "In-batch negatives：免费负样本",
                "body": "一个 batch 含 B 个 (u,i) 正样本对。对用户 u，batch 内其他 B−1 个物品 i'≠i 天然是负样本——无需额外采样，GPU 上矩阵乘 U @ I^T 一次算 B² 个得分，极大提升负例吞吐。\n\n这是对比学习（SimCLR、CLIP）与推荐双塔共用的技巧。注意 batch 内物品流行度分布会影响负例难度；超大 batch 或 memory bank 可缓解。",
                "diagram": """flowchart LR
  batch["Batch: B 个 u,i 对"] --> matmul["U @ I^T → B×B 得分矩阵"]
  matmul --> diag["对角线 = 正样本"]
  matmul --> off["非对角 = in-batch 负样本"]""",
            },
            {
                "step": 5,
                "title": "特征工程与多兴趣扩展",
                "body": "用户塔可接入长期画像（年龄、城市）、短期行为序列（最近点击，用 Transformer 池化）、上下文（设备、时段）。物品塔接入类目、文本 embedding、封面图特征。\n\n单用户向量难以表达多兴趣（既看体育又看美妆），MIND、SIM 等多向量召回在双塔基础上扩展。但核心范式不变：可分解、可索引、召回优先。",
            },
        ],
        "formulas": [
            {
                "title": "双塔内积",
                "latex": r"s(u,i)=\mathbf{v}_u^\top\mathbf{v}_i,\quad \mathbf{v}_u=f_u(u),\;\mathbf{v}_i=f_i(i)",
                "explanation": "用户塔与物品塔输出同维向量，内积为召回分。",
            },
            {
                "title": "Sampled Softmax",
                "latex": r"P(i|u)=\frac{\exp(s(u,i))}{\exp(s(u,i))+\sum_{j\in\mathcal{N}}\exp(s(u,j))}",
                "explanation": "N 为负样本集，常含 in-batch negatives。",
            },
        ],
        "mermaid_flow": None,
    },
    "ease": {
        "overview": "EASE（Embarrassingly Shallow Autoencoder, Steck 2019）对物品-物品线性自编码器有闭式解：一次矩阵求逆即得权重 W，约束 diag(W)=0 防止平凡恒等映射。在 MovieLens 等稀疏数据上常击败深度模型，是「简单方法未死」的强召回 baseline，但 O(n³) 求逆限制物品规模。",
        "architecture_diagram": """flowchart TB
  X["用户-物品交互矩阵 X"] --> norm["行 L2 归一化得 P"]
  P --> gram["G = P^T P + λI"]
  gram --> inv["求逆"]
  inv --> W["W = -D^{-1} P^T G^{-1} P, D=diag(λ)"]
  W --> zero["强制 diag(W)=0"]
  zero --> rec["推荐: x̂_u = x_u W"]""",
        "chapters": [
            {
                "step": 1,
                "title": "浅层自编码器视角",
                "body": "把每个用户看作二值/计数向量 x_u ∈ R^{|I|}，希望用物品间线性组合重构：x̂_u = x_u W，W ∈ R^{|I|×|I|} 是物品-物品权重矩阵。W_ij 大表示「有 j 的用户往往也有 i」。\n\n目标 min ‖X − XW‖_F² + λ‖W‖_F² 无约束时，W=I 是平凡最优（复制输入）。EASE 加 diag(W)=0 打破这一退化，迫使模型用其他物品预测每一个物品。",
                "latex": {
                    "title": "EASE 优化问题",
                    "latex": r"\min_{\mathbf{W}}\|\mathbf{X}-\mathbf{X}\mathbf{W}\|_F^2+\lambda\|\mathbf{W}\|_F^2\quad\text{s.t.}\;\mathrm{diag}(\mathbf{W})=\mathbf{0}",
                    "explanation": "Frobenius 重构误差 + L2 正则，对角为零约束。",
                },
            },
            {
                "step": 2,
                "title": "闭式解：为何「令人尴尬地浅」",
                "body": "带对角约束的岭回归逐列有解析解。令 G = P^T P + λI，其中 P 是归一化后的交互矩阵，则 W = −D^{-1} P^T G^{-1} P，D = diag(λ)。无需 SGD、无需调学习率，numpy 几行即可训练完毕。\n\n「Embarrassingly Shallow」指深度时代仍靠一层线性 + 闭式解就能打榜——提醒研究者强 baseline 不可省略。",
                "latex": {
                    "title": "闭式解",
                    "latex": r"\mathbf{W}=-\mathbf{D}^{-1}\mathbf{P}^\top\!\left(\mathbf{P}^\top\mathbf{P}+\lambda\mathbf{I}\right)^{-1}\mathbf{P},\quad \mathbf{D}=\mathrm{diag}(\lambda)",
                    "explanation": "P 为归一化交互矩阵；实际实现会对角置零再缩放。",
                },
            },
            {
                "step": 3,
                "title": "对角约束的必要性",
                "body": "若无 diag(W)=0，最优 W 趋向单位阵：物品 i 用自己预测自己，召回指标虚高但无泛化。置零后，预测物品 i 只能依赖用户历史中的其他物品 j≠i，与 ItemCF  spirit 一致但全局最优。\n\n实现上先按公式算 W，再把对角线手动设为 0（闭式解已内嵌约束，不同论文写法略有差异，核心是禁止自环）。",
            },
            {
                "step": 4,
                "title": "何时有效、何时失效",
                "body": "有效：物品数 n 在 10⁴~10⁵ 量级（MovieLens、Amazon 子集），交互稀疏、线性共现信号强。无效：n>10⁶ 时 G 求逆 O(n³) 不可行；强非线性、序列依赖、多模态场景下被深度模型超越。\n\n工业界常把 EASE 作离线 benchmark：新模型若跑不过 EASE，需重新审视复杂度是否值得。",
                "diagram": """flowchart TD
  small["物品 ~10⁴: EASE 极强"] --> ok["闭式解可行"]
  large["物品 >10⁶"] --> bad["求逆爆炸"]
  bad --> approx["EASE^r 近似 / ItemCF 替代"]""",
            },
            {
                "step": 5,
                "title": "NumPy 风格实现",
                "body": "下面代码展示 EASE 核心：构造 G = P^T P + λI，求逆得 W，对角置零。预测时对用户历史向量左乘 W，屏蔽已交互物品后取 Top-K。",
                "code": {
                    "title": "EASE 闭式解（NumPy）",
                    "language": "python",
                    "code": """import numpy as np

def fit_ease(X, lam=100.0):
    \"\"\"X: (n_users, n_items) 交互矩阵，可为 0/1 或计数\"\"\"
    # 列 L2 归一化（按物品）
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    P = X / norms

    G = P.T @ P + lam * np.eye(P.shape[1])
    G_inv = np.linalg.inv(G)
    W = -np.diag(1.0 / lam) @ P.T @ G_inv @ P
    np.fill_diagonal(W, 0.0)  # 强制 diag(W)=0
    return W

def recommend_ease(x_u, W, top_k=10):
    \"\"\"x_u: 用户历史向量; 返回 Top-K 物品索引\"\"\"
    scores = x_u @ W
    scores[x_u > 0] = -np.inf  # 已交互不推荐
    return np.argpartition(-scores, top_k)[:top_k]""",
                },
            },
        ],
        "formulas": [
            {
                "title": "EASE 目标",
                "latex": r"\min_{\mathbf{W}}\|\mathbf{X}-\mathbf{X}\mathbf{W}\|_F^2+\lambda\|\mathbf{W}\|_F^2\;\;\text{s.t.}\;\mathrm{diag}(\mathbf{W})=\mathbf{0}",
                "explanation": "线性自编码 + 对角零约束。",
            },
            {
                "title": "闭式解",
                "latex": r"\mathbf{W}=-\mathbf{D}^{-1}\mathbf{P}^\top\!\left(\mathbf{P}^\top\mathbf{P}+\lambda\mathbf{I}\right)^{-1}\mathbf{P}",
                "explanation": "一次矩阵求逆即完成训练。",
            },
        ],
        "mermaid_flow": None,
    },
    "popular": {
        "overview": "Popular（热门推荐）按全局交互次数或评分总和排序，对所有用户返回相同 Top-N 榜单。在 MovieLens 1M 上，《肖申克的救赎》《教父》等经典常年霸榜——它是个性化模型的「底线」：若 UserCF 跑不过热门，说明协同信号没学好。",
        "architecture_diagram": """flowchart LR
  R["MovieLens 1M 评分"] --> agg["按电影聚合 count / sum"]
  agg --> sort["降序排序"]
  sort --> topn["全局 Top-N 热门榜"]
  topn --> all["所有用户同一列表"]""",
        "chapters": [
            {
                "step": 1,
                "title": "最简单的「推荐」",
                "body": "热门基线统计每部电影被评次数 count(i) 或评分总和 sum(i)，按降序取 Top-N。无需用户 ID，无需训练，SQL GROUP BY 即可实现。\n\nMovieLens 1M 中《肖申克的救赎》有 2500+ 条评分、均分 4.5+，天然霸榜。新用户冷启动时，热门榜也是合理兜底——大多数人确实更可能接受经典高分片。",
                "latex": {
                    "title": "简单热度",
                    "latex": r"\mathrm{pop}(i)=\sum_{u} r_{ui}\quad\text{或}\quad \mathrm{pop}(i)=|\{u:r_{ui}>0\}|",
                    "explanation": "评分总和或交互次数；未区分用户个性。",
                },
            },
            {
                "step": 2,
                "title": "为什么必须报告 Popular 基线",
                "body": "推荐论文若不对比热门，Recall 数字可能「虚高」：矩阵极度稀疏时，推热门片容易命中测试集里的 blockbuster。工业 A/B 测试里，新模型必须显著击败「只推热门」才有上线价值。\n\nPopular 还提供 Recall@K 的上界参考：非个性化策略的天花板有限，个性化模型应在长尾覆盖上拉开差距，而非仅在头部重复热门。",
                "diagram": """flowchart TD
  model["你的模型 Recall@10"] --> cmp{"显著 > Popular?"}
  cmp -->|是| ok["协同信号有效"]
  cmp -->|否| fix["检查泄漏 / 特征 / 训练"]""",
            },
            {
                "step": 3,
                "title": "Bayesian Average：平衡质量与热度",
                "body": "纯 count 偏向「评的人多但分一般」的片。Bayesian Average 把物品均分向全局先验 m 收缩：score(i) = (C/(C+m))·avg_i + (m/(C+m))·μ，C 为评分数，μ 为全局均分，m 为先验强度（如 10）。\n\n效果：新片少量五星不会立刻超神，经典片大量四分稳步靠前。IMDB Top 250 用类似思路。MovieLens 实验中 m=10~50 是常见起点。",
                "latex": {
                    "title": "Bayesian Average",
                    "latex": r"\mathrm{score}(i)=\frac{C_i}{C_i+m}\bar{r}_i+\frac{m}{C_i+m}\mu",
                    "explanation": "C_i 为物品 i 评分数，m 为先验伪计数，μ 为全局均分。",
                },
            },
            {
                "step": 4,
                "title": "局限与组合策略",
                "body": "热门无个性化：电影爱好者和小众纪录片用户看到同一榜单。多样性差，无法挖掘长尾。生产系统把 Popular 作为多路召回之一（占 5–15% 槽位），与 CF、内容、双塔并行，再经精排融合。\n\n评估时务必固定 Popular 实现（同一 m、同一统计口径），避免基线被无意弱化。",
            },
            {
                "step": 5,
                "title": "MovieLens 统计示例",
                "body": "本教学站点对 MovieLens 1M 预计算热门榜：按评分数与 Bayesian 均分两种口径可切换。代码层面只需一次聚合 offline，在线 O(1) 查表返回。",
                "code": {
                    "title": "Popular + Bayesian Average",
                    "language": "python",
                    "code": """import numpy as np

def popular_scores(matrix, method="count", m=10):
    \"\"\"matrix: (users, items) 评分矩阵\"\"\"
    counts = (matrix > 0).sum(axis=0).astype(float)
    sums = matrix.sum(axis=0)
    mu = matrix[matrix > 0].mean()

    if method == "count":
        return counts
    if method == "sum":
        return sums
    # Bayesian average
    avg = np.where(counts > 0, sums / counts, 0.0)
    return (counts / (counts + m)) * avg + (m / (counts + m)) * mu""",
                },
            },
        ],
        "formulas": [
            {
                "title": "交互次数",
                "latex": r"\mathrm{pop}(i)=|\{u\in U: r_{ui}>0\}|",
                "explanation": "被多少用户评过/交互过。",
            },
            {
                "title": "Bayesian Average",
                "latex": r"\mathrm{score}(i)=\frac{C_i\bar{r}_i+m\mu}{C_i+m}",
                "explanation": "平衡样本量与均分，抑制小样本噪声。",
            },
        ],
        "mermaid_flow": None,
    },
    "random": {
        "overview": "Random 从用户未交互的候选集中均匀随机抽取 Top-K，提供 Recall@K、NDCG@K 的「概率下界」：任何有点信号的模型都应显著优于随机猜。在 MovieLens 1M（3883 部电影）上，Random@10 的期望 Recall 仅约 10/3883 ≈ 0.26%。",
        "architecture_diagram": """flowchart LR
  pool["候选池: 未交互物品"] --> uniform["均匀随机抽样 K 个"]
  uniform --> list["推荐列表"]
  list --> metrics["Recall / NDCG 下界对照"]""",
        "chapters": [
            {
                "step": 1,
                "title": "均匀随机在测什么",
                "body": "Random 策略对每个用户，从其未看过/未交互的物品中无放回均匀抽 K 个。它不使用任何用户或物品信息，期望命中测试集正例的概率仅由 K 与候选池大小决定。\n\n若候选池有 |I| 部电影，测试集平均每人 1 部相关片，则 Recall@K 期望 ≈ K/|I|（忽略测试正例是否在候选池外的修正）。这给出了「瞎猜」的基准线。",
                "latex": {
                    "title": "均匀分布",
                    "latex": r"P(\text{推荐 }i)=\frac{1}{|\mathcal{I}\setminus I_u|},\quad i\notin I_u",
                    "explanation": "在未交互集合上均匀；无个性化。",
                },
            },
            {
                "step": 2,
                "title": "MovieLens 上的数量级",
                "body": "MovieLens 1M 约 3883 部电影。Random@10 期望 Recall ≈ 10/3883 ≈ 0.26%。若某模型 Recall@10 只有 0.5%，看似很低，但已是随机的 2 倍——需结合基线解读。\n\nNDCG@10 对随机排序也接近 0，因相关物品几乎总排在列表末尾。报告指标时同时给出 Random、Popular、你的模型三线，读者才能判断提升是否有意义。",
            },
            {
                "step": 3,
                "title": "评估协议中的角色",
                "body": "学术 benchmark 要求：① Random 下界——证明模型非 trivial；② Popular 强基线——证明个性化有价值；③ 统计显著性——多次运行或 bootstrap。\n\nRandom 还可检测数据泄漏：若「随机」Recall 异常高，可能测试正例未从候选池剔除、或 train/test 有重叠。",
                "diagram": """flowchart TD
  rand["Random: 下界"] --> band["指标合理区间"]
  pop["Popular: 强非个性化基线"] --> band
  model["个性化模型"] --> band""",
            },
            {
                "step": 4,
                "title": "实现与可复现性",
                "body": "实现需固定随机种子以保证可复现；排除用户已交互物品；测试集物品必须在候选池内。下面代码展示单用户 Random@K 推荐的核心逻辑。",
                "code": {
                    "title": "Random 推荐",
                    "language": "python",
                    "code": """import numpy as np

def recommend_random(user_idx, matrix, top_k=10, rng=None):
    \"\"\"从未交互物品中均匀随机抽 top_k 个\"\"\"
    rng = rng or np.random.default_rng(42)
    rated = np.where(matrix[user_idx] > 0)[0]
    mask = np.ones(matrix.shape[1], dtype=bool)
    mask[rated] = False
    candidates = np.where(mask)[0]
    if len(candidates) <= top_k:
        return candidates
    return rng.choice(candidates, size=top_k, replace=False)

# 期望 Recall@K ≈ K / len(candidates)（单正例、均匀时）""",
                },
            },
            {
                "step": 5,
                "title": "与探索策略的区别",
                "body": "Random 用于评估下界，不是产品策略。线上随机探索（ε-greedy、Bandit）是为发现新物品故意注入随机性，目标不同。\n\n教学站点把 Random 与 Popular、UserCF 并列，方便同一用户同一数据集对比曲线——一眼看出协同过滤带来了多少倍于瞎猜的提升。",
            },
        ],
        "formulas": [
            {
                "title": "均匀随机",
                "latex": r"P(i)=\frac{1}{|\mathcal{C}_u|},\quad i\in\mathcal{C}_u",
                "explanation": "C_u 为用户 u 的未交互候选集。",
            },
            {
                "title": "期望 Recall@K",
                "latex": r"\mathbb{E}[\mathrm{Recall}@K]\approx\frac{K}{|\mathcal{I}|}",
                "explanation": "单正例、大候选池时的粗略下界。",
            },
        ],
        "mermaid_flow": None,
    },
}
