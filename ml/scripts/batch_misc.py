"""Teaching content for miscellaneous recommendation algorithms (BATCH_MISC)."""

BATCH_MISC = {
    "content-based": {
        "overview": "Content-Based 推荐不依赖「和你相似的用户」，而是把每部电影的类型、标签等内容编码成向量，再与用户历史偏好 profile 做相似度匹配。MovieLens 1M 提供 18 维 genres 多热向量——这是理解冷启动与信息茧房局限最直观的基线。",
        "architecture_diagram": """flowchart LR
  genres[MovieLens genres 18维] --> item_vec[物品内容向量 c_i]
  hist[用户历史高分电影] --> profile[用户偏好向量 p_u]
  item_vec --> sim[余弦相似度]
  profile --> sim
  sim --> rec[Top-N 推荐]""",
        "chapters": [
            {
                "step": 1,
                "title": "物品侧：MovieLens 类型向量",
                "body": "MovieLens 1M 为每部电影标注最多 3 个类型（Action、Comedy、Drama 等），共 18 类。工程上常用 multi-hot 向量 c_i ∈ {0,1}^{18}：出现过的类型置 1，其余为 0。\n\n与 UserCF 不同，content-based 只需要物品元数据，不需要其他用户的评分。新电影只要标注了类型，立刻就能进入候选池——这是它解决物品冷启动的核心优势。",
                "diagram": """flowchart TB
  movie[电影《Inception》] --> tags[Sci-Fi / Action / Thriller]
  tags --> vec["c_i = [0,1,0,...,1,0] 18维多热"]""",
                "latex": {
                    "title": "物品内容向量",
                    "latex": r"\mathbf{c}_i \in \{0,1\}^{|G|},\quad |G|=18\ \text{(MovieLens genres)}",
                    "explanation": "G 为类型集合；多热编码让「动作+科幻」与「纯动作」在向量空间里可区分。",
                },
            },
            {
                "step": 2,
                "title": "用户侧：从历史构建偏好 profile",
                "body": "给定用户 u 的历史喜欢集合 I_u（如评分 ≥ 4 的电影），将其内容向量聚合为用户偏好向量 p_u。最简单是等权平均；也可按评分加权，高分电影贡献更大。\n\n直觉：若 u 看过大量 Sci-Fi 与 Thriller，p_u 在这些维度上值高，未看过的同类型电影自然相似度高。profile 完全由 u 自己的历史决定，与邻居用户无关。",
                "latex": {
                    "title": "用户 profile（评分加权）",
                    "latex": r"\mathbf{p}_u=\frac{\sum_{i\in I_u} w_{ui}\,\mathbf{c}_i}{\sum_{i\in I_u} w_{ui}},\quad w_{ui}=r_{ui}-3",
                    "explanation": "w_ui 为相对均值的偏好强度；也可直接用 r_ui 作权重。",
                },
            },
            {
                "step": 3,
                "title": "相似度打分与推荐",
                "body": "对候选电影 i，计算 sim(p_u, c_i)，常用余弦相似度：向量夹角越小，内容越匹配。按分数降序取 Top-N 即为推荐列表。\n\nContent-based 可离线预计算物品向量；在线只需维护用户 profile（增量更新：新看一部电影就更新一次加权平均），延迟低、可解释性强：「因为你常看 Sci-Fi，推荐这部科幻片」。",
                "diagram": """flowchart LR
  pu[p_u 用户profile] --> cos[cos(p_u, c_i)]
  ci[c_i 候选电影] --> cos
  cos --> rank[降序 Top-N]""",
                "latex": {
                    "title": "余弦相似度",
                    "latex": r"\mathrm{sim}(u,i)=\frac{\mathbf{p}_u\cdot\mathbf{c}_i}{\|\mathbf{p}_u\|\,\|\mathbf{c}_i\|}",
                    "explanation": "取值 [0,1]；也可用 TF-IDF 扩展至新闻/文本场景。",
                },
            },
            {
                "step": 4,
                "title": "冷启动：新用户 vs 新物品",
                "body": "新物品：只要有 genres/描述/封面特征，立刻可算 c_i 并参与排序——不依赖交互积累。这是电商、新闻场景推新内容的首选路径之一。\n\n新用户：若没有任何历史，profile 为空，只能退化为热门或让用户选几个兴趣标签（onboarding）。Content-based 解决的是物品冷启动，用户冷启动仍需额外策略（问卷、人口统计、Popular）。",
                "diagram": """flowchart TD
  new_item[新电影有类型标签] --> ok[可立即推荐]
  new_user[新用户无历史] --> fail[profile 为空]
  fail --> fallback[热门 / 问卷 onboarding]""",
            },
            {
                "step": 5,
                "title": "局限：信息茧房与过度特化",
                "body": "Content-based 只推「和内容像」的东西：爱 Sci-Fi 的用户会不断收到 Sci-Fi，很难发现「口味相近但类型不同」的惊喜（如一部被 Sci-Fi 用户高分但标记为 Drama 的片）。这就是 filter bubble（过滤气泡）：推荐列表同质化，多样性差。\n\n类型标签也过于粗糙——两部同为 Action 的电影可能风格完全不同。工业界通常用 content 作一路召回，再与 CF、探索策略混合，而非单独依赖 content-based。",
            },
            {
                "step": 6,
                "title": "教学演示：MovieLens genres 上的 content-based",
                "body": "下面代码展示 MovieLens 风格的多热类型向量、用户 profile 构建与余弦推荐。真实系统中 genres 可替换为 TF-IDF 文本或 embedding，但逻辑相同：物品向量 + 用户 profile + 相似度。",
                "code": {
                    "title": "Content-Based 推荐（MovieLens genres）",
                    "language": "python",
                    "code": """import numpy as np

GENRES = ["Action","Adventure","Animation","Children","Comedy",
          "Crime","Documentary","Drama","Fantasy","Film-Noir",
          "Horror","Musical","Mystery","Romance","Sci-Fi",
          "Thriller","War","Western"]

def genre_vector(genre_str: str) -> np.ndarray:
    \"\"\"'Action|Sci-Fi' → 18 维多热向量\"\"\"
    vec = np.zeros(len(GENRES))
    for g in genre_str.split("|"):
        if g in GENRES:
            vec[GENRES.index(g)] = 1.0
    return vec

# 玩具数据：3 部电影 + 用户历史
items = {
    "Inception": genre_vector("Action|Sci-Fi|Thriller"),
    "Toy Story": genre_vector("Animation|Children|Comedy"),
    "Matrix":    genre_vector("Action|Sci-Fi"),
}
history = {"Inception": 5.0, "Matrix": 4.5}  # 用户 u 的高分历史

# 评分加权 profile
profile = sum(r * items[m] for m, r in history.items())
profile /= sum(history.values())

# 对未看过的电影算余弦相似度
def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

candidates = [m for m in items if m not in history]
scores = {m: cosine(profile, items[m]) for m in candidates}
# Toy Story 得分低 → 用户 profile 偏向 Sci-Fi/Action，而非 Animation""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "hybrid": {
        "overview": "没有单一模型能同时解决 CF 的用户冷启动、Content 的多样性不足、Bandit 的探索需求。Hybrid 推荐把多路信号按加权、级联或切换策略融合——现代工业推荐系统（多路召回 + 精排 + 重排）本质上就是大规模 hybrid 架构。",
        "architecture_diagram": """flowchart TB
  subgraph recall [多路召回 = Hybrid 第一层]
    cf[协同过滤召回]
    cb[内容召回]
    hot[热门召回]
    graph[图/序列召回]
  end
  recall --> merge[合并去重]
  merge --> rank[精排模型]
  rank --> rerank[重排: MMR/新鲜度/Bandit]
  rerank --> feed[最终列表]""",
        "chapters": [
            {
                "step": 1,
                "title": "为什么需要融合",
                "body": "UserCF/ItemCF 依赖交互数据：新用户、新物品表现差。Content-based 不依赖邻居，但推荐同质化、难跨类型发现。Popular 保底但无个性化。\n\nHybrid 的核心动机：各取所长、互补短板。Netflix、YouTube、淘宝的推荐栈从不是「一个模型打天下」，而是多模型协作。",
                "diagram": """flowchart LR
  cf[CF: 个性化强] --> gap1[用户/物品冷启动差]
  cb[Content: 新物品友好] --> gap2[多样性低]
  hybrid[Hybrid] --> both[互补]""",
            },
            {
                "step": 2,
                "title": "加权融合（Weighted Hybrid）",
                "body": "对同一候选物品 i，分别用 CF 和内容模型打分 s_CF、 s_content，线性加权得到最终分。α 可人工调参，也可用验证集学习最优权重，甚至让模型自己学 gate。\n\n适用场景：两路分数尺度可比、候选集重叠度高。MovieLens 上常见做法：CF 预测分与 genres 相似度加权。",
                "latex": {
                    "title": "加权融合",
                    "latex": r"\hat{s}_i=\alpha\,s_{\mathrm{CF}}(u,i)+(1-\alpha)\,s_{\mathrm{content}}(u,i)",
                    "explanation": "α∈[0,1]；α=1 退化为纯 CF，α=0 退化为纯 content。",
                },
            },
            {
                "step": 3,
                "title": "级联融合（Cascade Hybrid）",
                "body": "不是同时打分再合并，而是分阶段：先用快速粗筛模型（如 ItemCF 召回 Top-1000），再用精排模型（DNN/DeepFM）对子集精细打分。每级过滤缩小候选，计算预算可控。\n\n现代系统标准范式：召回（毫秒级，多路并行）→ 粗排 → 精排（百级候选）→ 重排（规则+多样性）。这本身就是级联 hybrid。",
                "diagram": """flowchart LR
  pool[百万候选] --> recall[召回 Top-1000]
  recall --> prerank[粗排 Top-200]
  prerank --> rank[精排 Top-50]
  rank --> rerank[重排 Top-10]""",
            },
            {
                "step": 4,
                "title": "切换融合（Switching Hybrid）",
                "body": "根据上下文选择不同模型，而非混合分数。典型规则：新用户（交互 < 5 次）→ Content/Popular；老用户 → CF/序列模型；新物品 → Content 召回加权。\n\n切换逻辑可用 if-else 规则，也可用 meta-learner 预测「当前该用哪条路」。好处是每路模型可独立优化，不必强行对齐分数尺度。",
                "diagram": """flowchart TD
  ctx{用户状态?}
  ctx -->|新用户| content[Content + Popular]
  ctx -->|活跃用户| cf[CF + 序列模型]
  ctx -->|新物品| cb_boost[Content 加权]""",
            },
            {
                "step": 5,
                "title": "特征级融合（Feature-level Hybrid）",
                "body": "更深层融合：把 CF 隐向量、content embedding、用户统计特征拼成一个大特征向量，输入统一的精排模型（如 Wide&Deep、DeepFM）。模型自己学习各信号的非线性组合，而非人工定 α。\n\n工业界主流：召回多路 → 合并后统一精排。精排模型的输入天然就是 hybrid 特征。",
                "latex": {
                    "title": "特征拼接",
                    "latex": r"\mathbf{x}_{ui}=\mathrm{concat}(\mathbf{p}_u^{\mathrm{CF}},\mathbf{c}_i,\mathbf{h}_u^{\mathrm{seq}},\ldots)",
                    "explanation": "多源特征进入同一预测头，由模型学习融合权重。",
                },
            },
            {
                "step": 6,
                "title": "现代多阶段 RS 就是 Hybrid",
                "body": "把上述策略对照真实架构：YouTube 用 DNN 精排 + 多路召回（watch/search）；淘宝用 GBDT+深度模型 + 实时特征。每一层解决不同问题，合在一起就是 hybrid。\n\n设计 hybrid 系统时先问：哪一路解决冷启动？哪一路保证相关性？哪一路负责探索与多样性？再决定加权、级联还是切换——而非盲目堆模型。",
                "code": {
                    "title": "三种融合策略示意",
                    "language": "python",
                    "code": """def weighted_hybrid(s_cf, s_cb, alpha=0.7):
    return alpha * s_cf + (1 - alpha) * s_cb

def cascade_hybrid(candidates, recall_fn, rank_fn, k_recall=1000, k_final=10):
    shortlist = recall_fn(candidates, k_recall)   # CF 召回
    return rank_fn(shortlist, k_final)              # DNN 精排

def switching_hybrid(user, item, s_cf, s_cb, min_interactions=5):
    if user.n_interactions < min_interactions:
        return s_cb  # 新用户走 content
    return s_cf      # 老用户走 CF""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "mmr": {
        "overview": "精排 Top-K 常出现「10 部都是同类型科幻片」——准确但单调。MMR（Maximal Marginal Relevance）在重排阶段贪心选取：每步选「与用户需求相关、但与已选列表差异最大」的电影，用 λ 平衡相关性与多样性。",
        "architecture_diagram": """flowchart LR
  ranked[精排 Top-100] --> mmr[MMR 贪心重排]
  mmr --> diverse[多样化 Top-10 列表]""",
        "chapters": [
            {
                "step": 1,
                "title": "多样性问题从哪来",
                "body": "按纯相关性排序时，相似物品分数接近，Top-10 可能全是同一导演、同一类型。用户首屏体验差：缺乏新鲜感，也错过跨类型发现。\n\nMMR 来自信息检索领域的 query 重排，推荐场景把「query」替换为用户 profile 或种子物品，把「文档」替换为候选电影。",
            },
            {
                "step": 2,
                "title": "MMR 边际准则",
                "body": "已选集合 S（初始为空）。每步从剩余候选中选 i，最大化：λ·Rel(i) − (1−λ)·max_{j∈S} Sim(i,j)。第一项保证相关；第二项惩罚与已选物品的相似（促进多样）。\n\nλ=1 退化为纯相关性排序；λ=0 只考虑多样性（可能推无关内容）。实践中 λ 常取 0.5–0.8，在准确与多样间折中。",
                "latex": {
                    "title": "MMR 选择准则",
                    "latex": r"\mathrm{MMR}=\arg\max_{i\notin S}\left[\lambda\,\mathrm{Rel}(i)-(1-\lambda)\max_{j\in S}\mathrm{Sim}(i,j)\right]",
                    "explanation": "Rel 为与用户的关联度（精排分）；Sim 为物品间相似度（类型/embedding）。",
                },
            },
            {
                "step": 3,
                "title": "贪心选择流程",
                "body": "算法贪心、逐槽填充：S ← ∅；重复 K 次：按 MMR 准则选最优 i*，S ← S ∪ {i*}。已选集合逐步扩大，后续选择自动避开与已选相似的内容。\n\n复杂度 O(K·|C|·|S|)，候选 |C| 为百级时可实时运行。非最优（全局多样性最大化是 NP-hard），但工程效果稳定。",
                "diagram": """flowchart TD
  S["S = ∅"] --> loop{选满 K 个?}
  loop -->|否| pick["i* = argmax MMR(i)"]
  pick --> add["S = S ∪ {i*}"]
  add --> loop
  loop -->|是| out[输出 S]""",
            },
            {
                "step": 4,
                "title": "λ 权衡与调参",
                "body": "λ 过大：列表仍同质化，多样性指标（ILD、Coverage）差。λ 过小：推荐偏离用户兴趣，点击率下降。\n\n调参方法：在验证集上网格搜索 λ，同时监控 Precision@K 与多样性指标。不同场景最优 λ 不同：音乐播放列表可偏低（鼓励探索），电商搜索可偏高（保证相关）。",
                "latex": {
                    "title": "λ 的两种极端",
                    "latex": r"\lambda=1:\ \text{纯精排}\quad;\quad \lambda=0:\ \text{纯去重/最大差异}",
                    "explanation": "业务需在 CTR 与多样性 KPI 间找 Pareto 最优点。",
                },
            },
            {
                "step": 5,
                "title": "电影推荐示例",
                "body": "用户 profile 偏向 Sci-Fi。精排 Top-5 全是《Matrix》《Inception》《Interstellar》《Blade Runner》《Arrival》。MMR 第一步仍选分最高的 Inception；第二步 Interstellar 与 Inception 类型重叠高，MMR 惩罚项大，可能改选《The Shawshank Redemption》（Drama，相关度尚可但类型不同）。\n\n最终列表可能是 2 部 Sci-Fi + 1 部 Drama + 1 部 Comedy + 1 部 Documentary——首屏更丰富。",
                "diagram": """flowchart LR
  pure[纯精排: 5×Sci-Fi] --> mmr_step[MMR 重排]
  mmr_step --> mix["2 Sci-Fi + Drama + Comedy + Doc"]""",
            },
            {
                "step": 6,
                "title": "教学演示：MMR 贪心重排",
                "body": "下面用 genres 余弦相似度作 Sim，精排分作 Rel，演示一步 MMR 如何从 Sci-Fi 列表中选出类型多样的子集。",
                "code": {
                    "title": "MMR 贪心重排",
                    "language": "python",
                    "code": """import numpy as np

def mmr_rerank(rel_scores, sim_matrix, k=5, lam=0.7):
    \"\"\"rel_scores: (n,) 精排分; sim_matrix: (n,n) 物品相似度\"\"\"
    n = len(rel_scores)
    selected, remaining = [], set(range(n))

    while len(selected) < k and remaining:
        best_i, best_score = None, -np.inf
        for i in remaining:
            rel = rel_scores[i]
            div_penalty = max(sim_matrix[i, j] for j in selected) if selected else 0
            score = lam * rel - (1 - lam) * div_penalty
            if score > best_score:
                best_score, best_i = score, i
        selected.append(best_i)
        remaining.remove(best_i)
    return selected

# 5 部 Sci-Fi 精排分接近 → MMR 会逐步选入类型不同的电影""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "freshness-rerank": {
        "overview": "新闻 feed、短视频流中，三天前的热点文章即使用户未看过，CTR 也远低于刚发布的内容。新鲜度重排在精排分上乘以时间衰减因子，平衡「用户可能喜欢」与「内容是否还有时效价值」。",
        "architecture_diagram": """flowchart LR
  score[精排分 s] --> decay["× exp(−λ·age)"]
  age[发布时长 age] --> decay
  decay --> rerank[重排后分数 s']""",
        "chapters": [
            {
                "step": 1,
                "title": "为什么时间 matters",
                "body": "电影推荐中，1994 年的《Shawshank》今天仍值得推；但新闻「某公司 Q3 财报」、短视频「今日热梗」48 小时后价值骤降。纯 CTR 模型会反复推历史高热内容，新内容得不到曝光，创作者生态受损。\n\n新鲜度重排是后处理规则，不改精排模型，只在最终排序阶段注入时效偏好。",
            },
            {
                "step": 2,
                "title": "指数时间衰减",
                "body": "最常见形式：s' = s · exp(−λ · age)，age 为发布至今的小时/天数，λ 控制衰减速度。λ 越大，老内容惩罚越重；λ=0 退化为纯精排。\n\n也可用电阶跃函数（24 小时内 ×1.5，之后 ×1.0）或分段衰减。指数形式平滑、可微，便于与 learning-to-rank 联合调参。",
                "latex": {
                    "title": "指数衰减",
                    "latex": r"s'(i)=s(i)\cdot e^{-\lambda\cdot\mathrm{age}(i)},\quad \mathrm{age}(i)=t_{\mathrm{now}}-t_{\mathrm{publish}}(i)",
                    "explanation": "s(i) 为精排原始分；age 单位需与 λ 匹配（小时或天）。",
                },
            },
            {
                "step": 3,
                "title": "新闻推荐场景",
                "body": "MIND 数据集每条新闻有发布时间。精排模型（如 NRMS、NPA）给出点击概率后，重排阶段对 age > 24h 的内容施加衰减。突发新闻窗口期可临时调低 λ 甚至反向 boost 新文。\n\n需与编辑策略配合：重大事件可能需「置顶」而非衰减；政治/财经类 λ 通常小于娱乐类。",
                "diagram": """flowchart TD
  news[新闻候选池] --> rank[精排 CTR]
  rank --> fresh["s' = s × exp(−λ·age)"]
  fresh --> feed[信息流 Top-20]""",
            },
            {
                "step": 4,
                "title": "短视频场景",
                "body": "短视频时效更短：热梗、挑战、BGM 潮流周期以天计。除发布 age 外，还可加入「互动增速」信号——最近 1 小时点赞增速高的新视频额外 boost。\n\n纯 freshness 会推低质新内容；常与质量分、完播率组合：s' = s · freshness(age) · quality_score。",
            },
            {
                "step": 5,
                "title": "与探索、MMR 的组合",
                "body": "Freshness 解决「老内容霸榜」；Bandit（UCB/TS）解决「新内容样本不足、CTR 估计不准」；MMR 解决「列表同质化」。三者可串联：精排 → freshness 加权 → MMR 多样化 → Bandit 插槽探索新 item。\n\n工业 feed 的重排层通常是多种规则的加权组合，freshness 是最基础的一维。",
                "diagram": """flowchart LR
  rank[精排] --> fresh[新鲜度]
  fresh --> mmr[MMR]
  mmr --> bandit[Bandit 探索槽]""",
            },
            {
                "step": 6,
                "title": "教学演示：时间衰减重排",
                "body": "下面演示对精排分应用指数衰减，观察同一高分新闻在不同 age 下的最终排序变化。",
                "code": {
                    "title": "新鲜度重排",
                    "language": "python",
                    "code": """import numpy as np

def freshness_rerank(scores, ages_hours, lam=0.05):
    \"\"\"scores: 精排分; ages_hours: 发布至今小时数\"\"\"
    decay = np.exp(-lam * ages_hours)
    return scores * decay

# 例：精排 0.9 的 48h 旧文 vs 精排 0.7 的 2h 新文
old = freshness_rerank(np.array([0.9]), np.array([48.0]))[0]  # ≈ 0.9×e^{-2.4}
new = freshness_rerank(np.array([0.7]), np.array([2.0]))[0]   # ≈ 0.7×e^{-0.1}
# 新文可能反超旧文 → 时效性注入成功""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "ucb": {
        "overview": "推荐系统面临永恒的探索-利用困境：只推已知高 CTR 物品学不到新片潜力；随机探索又损失短期收益。UCB（Upper Confidence Bound）多臂老虎机为每条臂（物品/类别）计算「均值 + 探索奖励」，理论上有 O(log T) 遗憾界，常用于新物品冷启动曝光。",
        "architecture_diagram": """flowchart TD
  arms[每条臂 = 物品/类目] --> stats["维护 n_a, μ̂_a"]
  stats --> ucb["UCB = μ̂ + c√(ln t / n_a)"]
  ucb --> pick[选最大臂展示]
  pick --> update[观测点击 → 更新统计]""",
        "chapters": [
            {
                "step": 1,
                "title": "多臂老虎机框架",
                "body": "K 条臂，每轮选一条展示，观测 reward（点击=1，未点击=0）。目标：最大化累计 reward，等价于最小化 regret（与始终选最优臂的差距）。\n\n推荐映射：每条臂 = 一个待曝光物品（或类目）；每轮 = 一个推荐槽位；reward = 用户是否点击。",
                "diagram": """flowchart LR
  t[时刻 t] --> select[选臂 a]
  select --> show[展示物品 a]
  show --> reward[观测 click / no-click]
  reward --> update[更新臂 a 统计]""",
            },
            {
                "step": 2,
                "title": "UCB1 公式与探索 bonus",
                "body": "对臂 a，维护被拉次数 n_a 和平均 reward μ̂_a。UCB1 选 argmax μ̂_a + c·√(ln t / n_a)。第二项是探索 bonus：n_a 越小，bonus 越大，鼓励尝试曝光少的臂。\n\nc 是探索系数（通常取 √2），控制探索激进程度。t 为总轮数，保证 bonus 随时间缓慢增长。",
                "latex": {
                    "title": "UCB1 选臂",
                    "latex": r"a_t=\arg\max_a\left[\hat{\mu}_a+c\sqrt{\frac{\ln t}{n_a(t)}}\right]",
                    "explanation": "μ̂_a 为经验 CTR；第二项为置信上界 bonus，样本越少 bonus 越大。",
                },
            },
            {
                "step": 3,
                "title": "直觉：为什么 bonus 有效",
                "body": "热门物品 n_a 很大，bonus ≈ 0，UCB ≈ μ̂——走利用。新物品 n_a=0 或很小，bonus 巨大，即使 μ̂ 尚不确定也会被选中——走探索。随着曝光增加，μ̂ 收敛，bonus 缩小，自然从探索转向利用。\n\n这比 ε-greedy（以 ε 概率随机）更智能：探索集中在「不确定」的臂上，而非盲目随机。",
            },
            {
                "step": 4,
                "title": "推荐中的冷启动物品",
                "body": "新上架电影/商品 CTR 估计不准（样本=0）。UCB 给新 item 高 bonus，保证最低曝光量以收集反馈。可与精排结合：只在 Top-M 候选内跑 UCB，或给新 item 单独开「探索槽」。\n\n注意：物品数以百万计时，臂太多——常按类目/聚类聚合为 K 条臂，或对 Top 召回子集做 bandit。",
                "diagram": """flowchart TD
  new_item[新物品 n_a≈0] --> high_bonus[高探索 bonus]
  hot_item[热门 n_a 大] --> low_bonus[bonus≈0]
  high_bonus --> explore[获得曝光机会]
  hot_item --> exploit[按 CTR 利用]""",
            },
            {
                "step": 5,
                "title": "局限与上下文扩展",
                "body": "标准 UCB 假设各臂 reward 分布固定、独立——忽略用户差异。真实推荐需 Contextual Bandit（LinUCB、Neural Bandit）：bonus 依赖用户特征。\n\n非平稳场景（CTR 随时间漂移）需 sliding window 或 discount UCB。UCB 选臂是确定性的（给定统计），不如 Thompson Sampling 平滑。",
            },
            {
                "step": 6,
                "title": "教学演示：UCB1 选臂",
                "body": "下面实现 UCB1，演示 3 个物品（2 个老物品 + 1 个新物品）在有限样本下如何选择。",
                "code": {
                    "title": "UCB1 多臂老虎机",
                    "language": "python",
                    "code": """import numpy as np

class UCB1:
    def __init__(self, n_arms, c=1.414):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)  # 累计 reward
        self.t = 0

    def select(self):
        self.t += 1
        for a in range(self.n_arms):
            if self.counts[a] == 0:
                return a  # 未试过的臂优先
        ucb = self.values / self.counts + self.c * np.sqrt(
            np.log(self.t) / self.counts
        )
        return int(np.argmax(ucb))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += reward

# 新物品 arm=2 因 n_a 小会获得高 bonus → 早期被频繁探索""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "thompson-sampling": {
        "overview": "Thompson Sampling（TS）用贝叶斯后验为每条臂维护 CTR 的概率分布，每轮从后验采样一个 θ，选采样值最大的臂。相比 UCB 的确定性 bonus，TS 探索更平滑，经验上 regret 常更优，是工业 A/B 与推荐探索的热门选择。",
        "architecture_diagram": """flowchart LR
  prior[Beta 先验] --> observe[观测点击/未点击]
  observe --> posterior[Beta 后验更新]
  posterior --> sample["采样 θ_a ~ Beta"]
  sample --> arm[选 argmax θ_a]""",
        "chapters": [
            {
                "step": 1,
                "title": "贝叶斯视角：CTR 是不确定的",
                "body": "UCB 把 μ̂ 当点估计再加 bonus。TS 认为 CTR 本身是随机变量：臂 a 的真实 CTR θ_a ~ Beta(α_a, β_a)。观测点击 → α+1；未点击 → β+1。Beta 是 Bernoulli 的共轭先验，更新闭式。\n\n后验均值 α/(α+β) 等价于「加先验的 CTR 估计」，但 TS 用的是整个分布，而非仅均值。",
                "latex": {
                    "title": "Beta-Bernoulli 后验更新",
                    "latex": r"\theta_a\sim\mathrm{Beta}(\alpha_a,\beta_a),\quad \alpha_a\leftarrow\alpha_a+\mathbb{1}[\mathrm{click}],\ \beta_a\leftarrow\beta_a+\mathbb{1}[\mathrm{no\text{-}click}]",
                    "explanation": "先验常取 Beta(1,1) 即 Uniform；也可 Beta(0.5,0.5) Jeffreys 先验。",
                },
            },
            {
                "step": 2,
                "title": "采样决策流程",
                "body": "每轮：对每条臂 a，从 Beta(α_a, β_a) 采样 θ̃_a；选 argmax θ̃_a 的臂展示；观测 reward 后更新对应 α 或 β。\n\n采样值高可能来自：① 后验均值高（好臂）；② 后验方差大（不确定的新臂）。两者自然平衡探索与利用，无需手工 bonus 公式。",
                "diagram": """flowchart TD
  loop[每轮 t] --> draw["θ̃_a ~ Beta(α_a, β_a) ∀a"]
  draw --> pick["a* = argmax θ̃_a"]
  pick --> show[展示臂 a*]
  show --> upd[更新 α 或 β]""",
            },
            {
                "step": 3,
                "title": "与 UCB 的对比",
                "body": "UCB：确定性选臂，bonus 公式显式；理论 regret 界清晰（O(log T)）。TS：随机选臂，regret 界证明更难，但有限 horizon 实验常优于 UCB。\n\n探索风格：UCB 可能在边界情况「抖动」；TS 通过采样天然随机化，A/B 流量分配更平滑。工业界 TS 部署更简单——无需调探索系数 c。",
                "latex": {
                    "title": "决策方式对比",
                    "latex": r"\text{UCB:}\ \arg\max\,\hat{\mu}+bonus\quad;\quad \text{TS:}\ \arg\max\,\tilde{\theta},\ \tilde{\theta}\sim\mathrm{Beta}(\alpha,\beta)",
                    "explanation": "UCB 利用置信上界；TS 利用后验采样。",
                },
            },
            {
                "step": 4,
                "title": "更平滑的探索",
                "body": "新臂 α=β=1（Uniform）：采样值均匀分布于 [0,1]，有合理概率被选中，但不会永远霸占（采样值随机）。随着数据积累，后验收缩至真实 CTR 附近，采样值稳定——自动从探索转向利用。\n\n对比 ε-greedy：TS 的探索量随不确定性自适应；ε-greedy 的探索量固定，与臂的质量无关。",
            },
            {
                "step": 5,
                "title": "推荐场景实践",
                "body": "每条候选物品维护 (α, β)；或在类目级做 TS 再映射到物品。与精排结合：在 Top-50 内做 TS 选 1 个探索槽，其余按精排。\n\nContextual TS（Linear TS、Neural TS）用用户特征调节先验，解决「不同用户对同一物品 CTR 不同」。非平稳 TS 可对 α,β 做指数衰减。",
            },
            {
                "step": 6,
                "title": "教学演示：Beta Thompson Sampling",
                "body": "下面实现 Bernoulli TS，对比 3 条臂在 100 轮后的选臂分布。",
                "code": {
                    "title": "Thompson Sampling (Beta-Bernoulli)",
                    "language": "python",
                    "code": """import numpy as np

class ThompsonSampling:
    def __init__(self, n_arms):
        self.alpha = np.ones(n_arms)   # 先验 Beta(1,1)
        self.beta = np.ones(n_arms)

    def select(self):
        samples = np.random.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm, reward):
        if reward:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1

# 真实 CTR: [0.3, 0.5, 0.1] — TS 会快速锁定 arm=1，同时早期探索 arm=2
ts = ThompsonSampling(3)
for _ in range(200):
    arm = ts.select()
    reward = np.random.rand() < [0.3, 0.5, 0.1][arm]
    ts.update(arm, reward)
# ts.alpha / (ts.alpha + ts.beta) → 后验 CTR 估计""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "kg-rec": {
        "overview": "纯 ID 协同过滤在稀疏数据下学不好 embedding，也无法解释「为什么推荐」。知识图谱用 (头实体, 关系, 尾实体) 三元组编码语义——电影→导演→其他电影、歌手→专辑→相似歌手——RippleNet 沿路径传播、KGAT 用注意力聚合，兼顾推荐与可解释性。",
        "architecture_diagram": """flowchart TB
  ui[user-item 交互] --> model[KG 推荐模型]
  kg["KG 三元组 (h,r,t)"] --> model
  model --> score[偏好预测]
  model --> path[可解释路径]""",
        "chapters": [
            {
                "step": 1,
                "title": "知识图谱与三元组",
                "body": "KG 由实体（电影、导演、演员、类型）和关系组成。每条知识是一个三元组 (h, r, t)，如 (Inception, directed_by, Nolan)、(Nolan, directed, Interstellar)。\n\n推荐中 KG 补充协同信号：用户只看过 Inception，KG 可沿 directed_by → Nolan → directed → Interstellar 发现相关电影，即使用户很少与看过 Interstellar 的人重叠。",
                "latex": {
                    "title": "三元组",
                    "latex": r"(h,r,t)\in\mathcal{G},\quad h,t\in\mathcal{E},\ r\in\mathcal{R}",
                    "explanation": "E 为实体集，R 为关系集；LastFM 中实体含 artist/album/user。",
                },
            },
            {
                "step": 2,
                "title": "KG 如何增强推荐",
                "body": "CF 只看 user-item 矩阵，数据稀疏时 embedding 学不好。KG 提供结构化先验：相似实体通过关系相连，传播偏好。\n\n额外收益：可解释性——推荐 Interstellar 因为「你喜欢 Nolan 的其他作品」，路径可在 UI 展示。冷启动物品只要有 KG 链接（导演、演员已知），就能被关联到。",
                "diagram": """flowchart LR
  user[用户看过 Inception] --> hop1[directed_by Nolan]
  hop1 --> hop2[directed Interstellar]
  hop2 --> rec[推荐 Interstellar]""",
            },
            {
                "step": 3,
                "title": "RippleNet：路径传播",
                "body": "RippleNet 从用户历史物品出发，在 KG 上逐跳传播「激活」。第 k 跳：对历史物品相关的三元组，用关系 embedding 变换尾实体，与用户 embedding 算内积得注意力权重，加权聚合尾实体 embedding 作为 k 跳响应。\n\n多跳 ripple 叠加后与候选物品 embedding 匹配打分。路径即 ripple 经过的三元组链，天然可解释。",
                "latex": {
                    "title": "RippleNet 第 k 跳响应",
                    "latex": r"\mathbf{o}_i^{(k)}=\sum_{(h,r,t)\in\mathcal{N}_i^{(k)}}\alpha_{iht}\,\mathbf{t},\quad \alpha_{iht}=\mathrm{softmax}(\mathbf{u}^\top\mathbf{r}\,\mathbf{t})",
                    "explanation": "N_i^{(k)} 为第 k 跳邻居三元组；u 为用户 embedding。",
                },
                "diagram": """flowchart TD
  hist[用户历史物品] --> hop1[1-hop 三元组]
  hop1 --> attn1[注意力加权]
  attn1 --> hop2[2-hop 三元组]
  hop2 --> attn2[注意力加权]
  attn2 --> score[与候选匹配]""",
            },
            {
                "step": 4,
                "title": "KGAT：图注意力聚合",
                "body": "KGAT 把 user-item 交互也视为 KG 中的关系（user_interact_item），在扩展图上做 GAT 式消息传递。对实体 i 的邻居 j，注意力 e_ij = LeakyReLU(a^T [e_i || e_r || e_j])，归一化后聚合邻居 embedding。\n\n相比 RippleNet 的固定跳数，KGAT 端到端学习注意力权重，自动发现哪些关系/邻居对推荐更重要。",
                "latex": {
                    "title": "KGAT 注意力系数",
                    "latex": r"\alpha_{ij}=\mathrm{softmax}_j\!\left(\mathrm{LeakyReLU}\!\left(\mathbf{a}^\top[\mathbf{e}_i\|\mathbf{e}_r\|\mathbf{e}_j]\right)\right)",
                    "explanation": "|| 为拼接；多层传播后得到用户/物品最终 embedding。",
                },
            },
            {
                "step": 5,
                "title": "可解释性：路径作为推荐理由",
                "body": "KG 推荐的一大优势是可生成自然语言解释：「推荐《Interstellar》，因为你喜欢 Christopher Nolan 的《Inception》」。RippleNet 的 ripple set 或 KGAT 的高注意力边即解释路径。\n\n工程落地：离线预计算热门路径模板；在线匹配用户历史触发对应模板。比 post-hoc 解释（LIME/SHAP）更忠实，因为路径是模型推理的一部分。",
            },
            {
                "step": 6,
                "title": "教学演示：三元组路径检索",
                "body": "下面用简化三元组表演示从用户历史出发的 2-hop 路径发现——RippleNet/KGAT 的直觉基础。",
                "code": {
                    "title": "KG 多跳路径发现",
                    "language": "python",
                    "code": """from collections import defaultdict

# 简化 KG: (head, relation, tail)
triples = [
    ("Inception", "directed_by", "Nolan"),
    ("Interstellar", "directed_by", "Nolan"),
    ("Dark Knight", "directed_by", "Nolan"),
    ("Inception", "genre", "Sci-Fi"),
    ("Matrix", "genre", "Sci-Fi"),
]

# 建索引: head → [(relation, tail), ...]
adj = defaultdict(list)
for h, r, t in triples:
    adj[h].append((r, t))

def ripple_paths(seed_items, max_hops=2):
    \"\"\"从种子物品出发找可达实体（RippleNet 直觉）\"\"\"
    visited = set(seed_items)
    frontier = set(seed_items)
    for hop in range(max_hops):
        next_frontier = set()
        for entity in frontier:
            for rel, tail in adj.get(entity, []):
                if tail not in visited:
                    visited.add(tail)
                    next_frontier.add(tail)
        frontier = next_frontier
    return visited - set(seed_items)

# ripple_paths(["Inception"]) → {Nolan, Sci-Fi, Interstellar, ...}""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "multimodal-rec": {
        "overview": "纯 ID embedding 对新物品是随机向量——没有交互就没有信号。多模态推荐用 BERT 编码标题描述、CLIP 编码封面图像，将文本/图像映射到统一语义空间，新物品仅凭内容即可入索引，显著缓解物品冷启动。",
        "architecture_diagram": """flowchart LR
  text[标题/描述] --> bert[BERT Text Encoder]
  image[封面图] --> clip[CLIP Image Encoder]
  bert --> fuse[融合层]
  clip --> fuse
  fuse --> emb[物品多模态 embedding]
  emb --> rec[向量召回/精排]""",
        "chapters": [
            {
                "step": 1,
                "title": "纯 ID 模型的语义缺失",
                "body": "矩阵分解、双塔召回用 item_id 查 embedding 表。新 item 的 embedding 随机初始化，没有交互梯度就学不好——冷启动推荐只能推热门。\n\n物品天然携带多模态内容：电商有标题+主图，视频有封面+简介，音乐有专辑图+标签。这些内容蕴含语义，可用预训练模型提取，不依赖交互。",
            },
            {
                "step": 2,
                "title": "文本编码：BERT",
                "body": "物品标题、描述、评论摘要输入 BERT（或 Sentence-BERT），取 [CLS] 或 mean pooling 得到文本向量 e_text ∈ R^d。BERT 在大规模语料预训练，「科幻」「悬疑」等语义已编码。\n\nAmazon Reviews 场景：商品 title + description 拼接输入，离线批量编码建索引，在线用户 query 或历史 title 同样编码后做 ANN 检索。",
                "diagram": """flowchart LR
  title[商品标题+描述] --> tok[BERT Tokenizer]
  tok --> bert[BERT Encoder]
  bert --> et["e_text ∈ R^768"]""",
            },
            {
                "step": 3,
                "title": "图像编码：CLIP",
                "body": "CLIP 在 4 亿图文对上预训练，图像 encoder 与文本 encoder 映射到同一空间：语义相近的图文距离近。物品封面/海报过 CLIP image encoder 得 e_img。\n\n关键性质：e_img 与 e_text 可比——「红色运动鞋图片」与「running shoes」文本 embedding 接近。这支持跨模态检索：用户搜文本，召回图像相似的物品。",
                "latex": {
                    "title": "CLIP 对比学习",
                    "latex": r"\mathcal{L}=-\log\frac{\exp(\mathrm{sim}(\mathbf{e}_I,\mathbf{e}_T)/\tau)}{\sum_j\exp(\mathrm{sim}(\mathbf{e}_I,\mathbf{e}_{T_j})/\tau)}",
                    "explanation": "图文配对拉近、非配对推远；τ 为温度。",
                },
            },
            {
                "step": 4,
                "title": "多模态融合策略",
                "body": "常见融合：① Early fusion：concat(e_text, e_img) 后过 MLP；② Late fusion：分别算 text-match 和 image-match 分数再加权；③ Attention fusion：学习动态权重 α·e_text + (1−α)·e_img，缺图时 α=1。\n\n工业实践：离线融合好 embedding 存向量库；精排阶段与 ID embedding、统计特征 concat 输入 DNN。",
                "latex": {
                    "title": "融合 embedding",
                    "latex": r"\mathbf{e}_i=\mathrm{Fusion}(\mathbf{e}_i^{\mathrm{text}},\mathbf{e}_i^{\mathrm{img}})=\mathbf{W}[\mathbf{e}_i^{\mathrm{text}}\|\mathbf{e}_i^{\mathrm{img}}]+\mathbf{b}",
                    "explanation": "也可用 cross-attention 让两模态互相关注。",
                },
            },
            {
                "step": 5,
                "title": "冷启动：新物品仅凭内容入索引",
                "body": "新商品上架 → 提取 title + 主图 → BERT + CLIP 编码 → 写入向量索引（Faiss/Milvus）。无需等待交互积累，立刻可被「内容相似」的用户历史召回。\n\n对比：纯 ID 模型需数百次曝光才学好 embedding；多模态模型 Day-0 即可参与排序。电商大促海量新品上架场景尤为关键。",
                "diagram": """flowchart TD
  new[新商品上架] --> enc[离线 BERT+CLIP 编码]
  enc --> index[写入 ANN 索引]
  index --> recall[Day-0 可召回]""",
            },
            {
                "step": 6,
                "title": "教学演示：双塔多模态融合",
                "body": "下面演示文本/图像 embedding 的 concat 融合与余弦检索——真实系统中 encoder 替换为 BERT/CLIP 即可。",
                "code": {
                    "title": "多模态物品 embedding 融合",
                    "language": "python",
                    "code": """import numpy as np

def fuse_embeddings(e_text, e_img, W=None):
    \"\"\"Early fusion: concat + 线性投影\"\"\"
    if e_img is None:
        return e_text  # 缺图时退化为纯文本
    concat = np.concatenate([e_text, e_img])
    if W is None:
        W = np.eye(len(concat))[: e_text.shape[0]]  # 简化：取文本维
    return W @ concat

# 用户历史物品的融合 embedding 平均 → profile
def user_profile(history_embs):
    return np.mean(history_embs, axis=0)

def recommend(profile, candidate_embs, k=10):
    sims = candidate_embs @ profile / (
        np.linalg.norm(candidate_embs, axis=1) * np.linalg.norm(profile) + 1e-9
    )
    return np.argsort(-sims)[:k]

# 新物品只要有 text/image 编码，即可进入 candidate_embs""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "llm-rag-rec": {
        "overview": "大模型擅长理解自然语言意图和生成解释，但无法把百万物品塞进 context window，且有幻觉风险。LLM+RAG 推荐先用检索器（向量/BM25）召回 Top-K 候选与相关文档，再让 LLM 基于 grounded 上下文做重排、生成理由或对话式推荐。",
        "architecture_diagram": """flowchart LR
  query[用户意图/历史] --> retriever[检索器 Top-K]
  corpus[物品库/评论/知识] --> retriever
  retriever --> ctx[上下文文档]
  ctx --> llm[LLM]
  llm --> rec[推荐列表 + 解释]""",
        "chapters": [
            {
                "step": 1,
                "title": "为什么 LLM 不能直接推荐",
                "body": "GPT 类模型的 context 有限（4K–128K tokens），百万级物品 catalog 无法全部输入。训练数据截止导致不认识新物品。直接让 LLM 「推荐 10 部电影」可能 hallucinate 不存在的片名或编造评分。\n\nRAG（Retrieval-Augmented Generation）核心思路：先检索相关片段，再让 LLM 基于检索结果生成——把 LLM 的推理能力建立在可验证的外部知识上。",
                "diagram": """flowchart TD
  bad[百万物品塞 prompt] --> fail[超 context / 幻觉]
  good[先检索 Top-K] --> rag[LLM 读 K 条 grounded 文档]
  rag --> ok[可控输出]""",
            },
            {
                "step": 2,
                "title": "检索器：召回 grounded 上下文",
                "body": "检索器可以是：① 向量检索（用户 embedding 或 query 文本 → ANN 搜物品/metadata）；② BM25 关键词检索（搜评论、剧情简介）；③ 混合检索（HyDE、RRF 融合）。\n\n召回 Top-K（K=20–100）物品标题、描述、用户评论片段、知识图谱路径，拼成 prompt 上下文。K 太小漏候选，太大超 context 且引入噪声。",
                "latex": {
                    "title": "RAG 生成",
                    "latex": r"P(y\mid q)=\sum_{d\in\mathrm{TopK}(q)}P(y\mid q,d)\,P(d\mid q)",
                    "explanation": "检索文档 d 作为条件，LLM 生成推荐 y；P(d|q) 由 retriever 打分。",
                },
            },
            {
                "step": 3,
                "title": "LLM 的角色：重排、解释、对话",
                "body": "LLM 不适合从零生成百万选 10，但擅长：① 对 Top-K 重排（读描述判断哪个最匹配「周末家庭喜剧」）；② 生成自然语言推荐理由；③ 多轮对话澄清偏好（「不要太 violent」→ 过滤重排）。\n\nPrompt 模板示例：「用户历史：{history}。候选：{candidates}。请按匹配度排序并说明理由。」",
            },
            {
                "step": 4,
                "title": "延迟挑战",
                "body": "传统召回+精排链路 P99 延迟 < 50ms。LLM 推理（尤其大模型）单次 200ms–数秒，难以直接放在在线主路径。\n\n工程策略：LLM 只用于非实时场景（「帮我选礼物」对话页）；在线 feed 用传统模型，LLM 离线生成解释文案缓存；用小模型（Llama-8B）蒸馏大模型能力；检索+LLM 流水线并行。",
                "diagram": """flowchart LR
  online[在线 feed] --> fast[传统召回+精排 <50ms]
  dialog[对话推荐页] --> slow[Retriever + LLM 1-3s]
  offline[离线] --> cache[LLM 生成解释缓存]""",
            },
            {
                "step": 5,
                "title": "幻觉与 grounding",
                "body": "LLM 可能推荐检索结果中不存在的物品、编造演员、错误归因。缓解：① 约束输出为检索 Top-K 的子集（structured output / JSON schema）；② 要求 LLM 引用检索文档 ID；③ 后验校验：输出 item_id 必须在候选集内。\n\nRAG 不消除幻觉但大幅降低——LLM 被「锚定」在检索到的真实文档上，而非凭空生成。",
            },
            {
                "step": 6,
                "title": "教学演示：Retriever + LLM 流水线",
                "body": "下面演示检索→构建 prompt→（模拟）LLM 重排的骨架。真实部署替换 retriever 为向量库、LLM 为 API 调用。",
                "code": {
                    "title": "LLM+RAG 推荐骨架",
                    "language": "python",
                    "code": """def retrieve(query: str, corpus: list[dict], k=20) -> list[dict]:
    \"\"\"简化：关键词匹配；生产环境用向量 ANN\"\"\"
    scored = []
    for item in corpus:
        text = item["title"] + " " + item.get("desc", "")
        score = sum(1 for w in query.split() if w.lower() in text.lower())
        scored.append((score, item))
    scored.sort(reverse=True)
    return [item for _, item in scored[:k]]

def build_prompt(query, candidates):
    ctx = "\\n".join(f"- [{c['id']}] {c['title']}: {c.get('desc','')}"
                     for c in candidates)
    return f\"\"\"用户请求: {query}
候选物品:
{ctx}
请从候选中选出最匹配的 5 个，仅输出 id 列表，不要编造候选外的物品。\"\"\"

# prompt = build_prompt("周末家庭喜剧", retrieve(...))
# response = llm.generate(prompt)  →  grounded 重排""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "agentic-rs": {
        "overview": "传统推荐是「特征进、分数出」的单步函数。Agentic RS 把大模型当作 Planner：理解复杂意图、分解子任务、调用召回/搜索/过滤等工具、多步推理后给出推荐——适合「plan 周末约会：晚餐+电影+不要太贵」这类跨域、多约束场景。",
        "architecture_diagram": """flowchart TB
  user[用户需求] --> planner[Agent Planner LLM]
  planner --> t1[Tool: 召回服务]
  planner --> t2[Tool: 过滤器]
  planner --> t3[Tool: 知识库查询]
  t1 --> memory[记忆/状态]
  t2 --> memory
  t3 --> memory
  memory --> planner
  planner --> answer[推荐结果 + 推理链]""",
        "chapters": [
            {
                "step": 1,
                "title": "从打分函数到智能体",
                "body": "传统 RS：fixed pipeline（召回→精排→重排），无法处理「附近 500 元以内、女友喜欢的、今晚能看的 3D 电影」这类复合约束。Agent 把推荐建模为序贯决策：理解意图 → 规划步骤 → 执行工具 → 观察结果 → 修正计划。\n\nLLM 作为 central planner，具备自然语言理解、任务分解、反思能力——这是单步模型不具备的。",
                "diagram": """flowchart LR
  fixed[固定 pipeline] --> rigid[难处理复合约束]
  agent[Agent 动态规划] --> flex[多步推理+工具调用]""",
            },
            {
                "step": 2,
                "title": "Planner：任务分解与规划",
                "body": "用户输入复杂 query，Planner（LLM）输出 structured plan：Step1 解析约束（价格/位置/偏好）；Step2 调用电影召回 tool；Step3 调用排片 API filter；Step4 调用餐厅搜索 tool；Step5 组合方案并生成解释。\n\nPlan 可 ReAct 风格迭代：Thought → Action(tool call) → Observation → 下一步 Thought。失败时（如无 3D 场次）自动降级或追问用户。",
                "latex": {
                    "title": "Agent 循环",
                    "latex": r"a_t=\pi(s_t),\quad s_{t+1}=\mathcal{T}(s_t,a_t,o_t),\quad o_t=\mathrm{Tool}(a_t)",
                    "explanation": "π 为 LLM 策略；s 为状态（对话+中间结果）；o 为工具返回观测。",
                },
            },
            {
                "step": 3,
                "title": "Tools：召回、搜索、过滤作为工具",
                "body": "Agent 不自己「猜」推荐，而是调用专业工具：① recall_tool(user_id, category, k=50) → 候选列表；② filter_tool(candidates, constraints) → 过滤后子集；③ search_tool(query) → 外部知识（影评、排片）；④ profile_tool(user_id) → 用户画像。\n\n工具接口即 function calling schema，LLM 选工具+填参数，系统执行后返回 JSON 观测。传统 RS 各模块变成 Agent 的「手脚」。",
                "diagram": """flowchart TD
  agent[Agent] --> recall[recall_tool]
  agent --> filter[filter_tool]
  agent --> search[search_tool]
  agent --> profile[profile_tool]
  recall --> obs[Observation JSON]
  filter --> obs
  search --> obs
  profile --> obs
  obs --> agent""",
            },
            {
                "step": 4,
                "title": "多步推理与记忆",
                "body": "复杂推荐需多轮 tool call：先查 profile 发现用户不喜欢 horror → 调 recall 时 exclude horror → 发现候选太少 → 放宽约束或调 hybrid 召回 → 最终组合。\n\nMemory 模块存储：对话历史、中间候选、用户反馈、已排除选项。Planner 每步读取 memory 决定下一步——避免重复推荐已拒绝物品。",
            },
            {
                "step": 5,
                "title": "人机协同与反思",
                "body": "用户说「太贵了」→ Agent 更新 budget 约束 → 重新 filter → 返回新列表。用户说「第二个不错但想换菜系」→ Agent 锁定 movie 选择 → 只重搜 restaurant。\n\nReflection：Agent 检查最终方案是否满足所有约束（self-critique prompt），不满足则回退重规划。这比单次精排更贴近真实决策助理。",
            },
            {
                "step": 6,
                "title": "教学演示：ReAct 推荐 Agent 骨架",
                "body": "下面演示 Planner 循环：LLM 决定调哪个 tool、解析 observation、迭代直到输出最终推荐。",
                "code": {
                    "title": "Agentic RS ReAct 循环",
                    "language": "python",
                    "code": """TOOLS = {
    "recall": lambda user_id, k=20: [{"id": 1, "title": "Inception"}, ...],
    "filter": lambda items, genre_exclude=[]: [i for i in items if i not in genre_exclude],
    "profile": lambda user_id: {"likes": ["Sci-Fi"], "dislikes": ["Horror"]},
}

def agentic_recommend(query: str, max_steps=5):
    state = {"query": query, "candidates": [], "messages": []}
    for step in range(max_steps):
        # LLM 决定下一步 action（此处用规则模拟）
        profile = TOOLS["profile"]("user_1")
        state["candidates"] = TOOLS["recall"]("user_1", k=20)
        state["candidates"] = TOOLS["filter"](
            state["candidates"], genre_exclude=profile["dislikes"]
        )
        # 真实系统: action = llm.plan(state); obs = TOOLS[action.name](**action.args)
        if state["candidates"]:
            return state["candidates"][:5]  # 最终推荐
    return []

# Agent 价值：动态决定调用顺序与参数，非固定 pipeline""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
}
