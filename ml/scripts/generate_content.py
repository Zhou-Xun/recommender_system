"""Generate algorithm catalog and detail JSON with step-by-step principles."""

from __future__ import annotations

import json
from pathlib import Path

from principle_content import CATEGORY_TEMPLATES, PRINCIPLES

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "content"
ALGOS_DIR = CONTENT / "algorithms"

DEFINITIONS = [
    dict(slug="usercf", name="UserCF", name_en="User-based Collaborative Filtering", category="collaborative-filtering",
         difficulty="beginner", datasets=["movielens-1m"], tags=["CF", "memory-based"], demo_mode="live",
         summary="基于用户相似度的协同过滤：找品味相近的邻居，用他们的评分预测你的喜好。"),
    dict(slug="itemcf", name="ItemCF", name_en="Item-based Collaborative Filtering", category="collaborative-filtering",
         difficulty="beginner", datasets=["movielens-1m"], tags=["CF", "memory-based"], demo_mode="live",
         summary="基于物品相似度：根据你喜欢的电影，推荐与之相似的其他电影。"),
    dict(slug="svd", name="传统 SVD", name_en="Singular Value Decomposition", category="matrix-factorization",
         difficulty="intermediate", datasets=["movielens-1m"], tags=["MF", "linear-algebra"], demo_mode="concept",
         summary="经典矩阵分解，要求稠密矩阵，不适合真实推荐稀疏数据。"),
    dict(slug="funksvd", name="FunkSVD / LFM", name_en="FunkSVD Latent Factor Model", category="matrix-factorization",
         difficulty="intermediate", datasets=["movielens-1m"], tags=["MF", "SGD"], demo_mode="live",
         summary="用 SGD 在稀疏评分上学习隐向量，工业界矩阵分解基石。"),
    dict(slug="svd-plus-plus", name="SVD++", name_en="SVD++", category="matrix-factorization",
         difficulty="advanced", datasets=["movielens-1m"], tags=["MF", "implicit"], demo_mode="precomputed",
         summary="在 MF 基础上加入隐式反馈邻居项，兼顾评分与浏览。"),
    dict(slug="lr", name="逻辑回归", name_en="Logistic Regression", category="ctr-ranking",
         difficulty="beginner", datasets=["movielens-1m", "criteo"], tags=["CTR", "linear"], demo_mode="live",
         summary="CTR 预估基线：稀疏特征线性加权 + sigmoid。"),
    dict(slug="poly2", name="Poly2", name_en="Polynomial Feature Crossing", category="feature-crossing",
         difficulty="intermediate", datasets=["criteo"], tags=["crossing"], demo_mode="concept",
         summary="暴力二阶交叉，参数爆炸且无法泛化稀疏组合。"),
    dict(slug="fm", name="FM", name_en="Factorization Machines", category="feature-crossing",
         difficulty="intermediate", datasets=["movielens-1m", "criteo"], tags=["crossing", "CTR"], demo_mode="live",
         summary="O(kn) 自动二阶特征交叉，CTR 经典模型。"),
    dict(slug="ffm", name="FFM", name_en="Field-aware Factorization Machines", category="feature-crossing",
         difficulty="advanced", datasets=["criteo"], tags=["crossing", "field"], demo_mode="precomputed",
         summary="按特征域区分隐向量，交叉更精细。"),
    dict(slug="neumf", name="NeuMF / NCF", name_en="Neural Matrix Factorization", category="neural-cf",
         difficulty="advanced", datasets=["movielens-1m"], tags=["deep", "NCF"], demo_mode="precomputed",
         summary="GMF + MLP 双塔，用神经网络替代点积。"),
    dict(slug="gbdt-lr", name="GBDT + LR", name_en="GBDT + Logistic Regression", category="ctr-ranking",
         difficulty="intermediate", datasets=["criteo"], tags=["CTR", "ensemble"], demo_mode="precomputed",
         summary="GBDT 叶子节点作为组合特征，再训练 LR。"),
    dict(slug="pnn", name="PNN", name_en="Product-based Neural Network", category="ctr-ranking",
         difficulty="advanced", datasets=["criteo"], tags=["deep", "product-layer"], demo_mode="precomputed",
         summary="Product 层显式建模特征内积/外积交叉。"),
    dict(slug="wide-deep", name="Wide & Deep", name_en="Wide and Deep Learning", category="ctr-ranking",
         difficulty="advanced", datasets=["movielens-1m", "criteo"], tags=["deep"], demo_mode="precomputed",
         summary="Wide 记忆 + Deep 泛化，Google Play 经典架构。"),
    dict(slug="ftrl", name="FTRL", name_en="Follow The Regularized Leader", category="ctr-ranking",
         difficulty="advanced", datasets=["criteo"], tags=["online-learning"], demo_mode="concept",
         summary="高维稀疏在线优化，Wide 部分常用。"),
    dict(slug="dcn", name="Deep & Cross / DCN", name_en="Deep & Cross Network", category="ctr-ranking",
         difficulty="advanced", datasets=["criteo"], tags=["crossing", "deep"], demo_mode="precomputed",
         summary="Cross Network 自动高阶交叉。"),
    dict(slug="deepfm", name="DeepFM", name_en="Deep Factorization Machine", category="ctr-ranking",
         difficulty="advanced", datasets=["criteo"], tags=["deep", "FM"], demo_mode="precomputed",
         summary="FM 低阶 + DNN 高阶并行。"),
    dict(slug="xdeepfm", name="xDeepFM", name_en="xDeepFM", category="ctr-ranking",
         difficulty="expert", datasets=["criteo"], tags=["deep", "CIN"], demo_mode="precomputed",
         summary="CIN 显式高阶交叉。"),
    dict(slug="popular", name="Popular", name_en="Popularity Baseline", category="baselines",
         difficulty="beginner", datasets=["movielens-1m"], tags=["baseline"], demo_mode="live",
         summary="按全局热度排序的基线。"),
    dict(slug="random", name="Random", name_en="Random Baseline", category="baselines",
         difficulty="beginner", datasets=["movielens-1m"], tags=["baseline"], demo_mode="live",
         summary="随机推荐基线。"),
    dict(slug="content-based", name="Content-Based", name_en="Content-Based Filtering", category="baselines",
         difficulty="beginner", datasets=["movielens-1m"], tags=["content"], demo_mode="precomputed",
         summary="基于电影类型等内容特征匹配用户偏好。"),
    dict(slug="hybrid", name="Hybrid", name_en="Hybrid Recommendation", category="baselines",
         difficulty="intermediate", datasets=["movielens-1m"], tags=["ensemble"], demo_mode="concept",
         summary="融合协同过滤与内容推荐。"),
    dict(slug="bpr", name="BPR", name_en="Bayesian Personalized Ranking", category="retrieval",
         difficulty="intermediate", datasets=["movielens-1m"], tags=["implicit"], demo_mode="precomputed",
         summary="成对排序优化隐式反馈。"),
    dict(slug="two-tower", name="Two-Tower", name_en="Two-Tower DSSM", category="retrieval",
         difficulty="advanced", datasets=["movielens-1m"], tags=["embedding", "ANN"], demo_mode="precomputed",
         summary="双塔召回 + 向量检索。"),
    dict(slug="ease", name="EASE", name_en="Embarrassingly Shallow Autoencoders", category="retrieval",
         difficulty="advanced", datasets=["movielens-1m"], tags=["linear"], demo_mode="concept",
         summary="闭式解浅层自编码器召回。"),
    dict(slug="fpmc", name="FPMC", name_en="Factorizing Personalized Markov Chains", category="sequential",
         difficulty="advanced", datasets=["movielens-1m"], tags=["sequence"], demo_mode="concept",
         summary="MF + 马尔可夫链序列转移。"),
    dict(slug="gru4rec", name="GRU4Rec", name_en="GRU4Rec", category="sequential",
         difficulty="advanced", datasets=["movielens-1m"], tags=["RNN"], demo_mode="concept",
         summary="RNN 会话序列推荐开创工作。"),
    dict(slug="din", name="DIN", name_en="Deep Interest Network", category="sequential",
         difficulty="advanced", datasets=["movielens-1m", "criteo"], tags=["attention"], demo_mode="precomputed",
         summary="目标注意力聚合用户历史兴趣。"),
    dict(slug="dien", name="DIEN", name_en="Deep Interest Evolution Network", category="sequential",
         difficulty="expert", datasets=["criteo"], tags=["attention", "GRU"], demo_mode="precomputed",
         summary="兴趣演化 GRU + 注意力。"),
    dict(slug="sasrec", name="SASRec", name_en="Self-Attentive Sequential Recommendation", category="sequential",
         difficulty="advanced", datasets=["movielens-1m"], tags=["transformer"], demo_mode="precomputed",
         summary="Transformer 自注意力序列推荐。"),
    dict(slug="bert4rec", name="BERT4Rec", name_en="BERT4Rec", category="sequential",
         difficulty="expert", datasets=["movielens-1m"], tags=["transformer"], demo_mode="precomputed",
         summary="双向 Transformer 掩码序列推荐。"),
    dict(slug="ngcf", name="NGCF", name_en="Neural Graph Collaborative Filtering", category="graph",
         difficulty="advanced", datasets=["movielens-1m"], tags=["GNN"], demo_mode="concept",
         summary="非线性图卷积协同过滤。"),
    dict(slug="lightgcn", name="LightGCN", name_en="LightGCN", category="graph",
         difficulty="advanced", datasets=["movielens-1m"], tags=["GNN"], demo_mode="precomputed",
         summary="简化线性图卷积，工业图推荐常用。"),
    dict(slug="sr-gnn", name="SR-GNN", name_en="Session-based GNN", category="graph",
         difficulty="expert", datasets=["movielens-1m"], tags=["GNN", "session"], demo_mode="concept",
         summary="会话图神经网络。"),
    dict(slug="mmr", name="MMR 重排", name_en="Maximal Marginal Relevance", category="reranking",
         difficulty="intermediate", datasets=["movielens-1m"], tags=["diversity"], demo_mode="concept",
         summary="相关性与多样性边际重排。"),
    dict(slug="freshness-rerank", name="新鲜度重排", name_en="Freshness Reranking", category="reranking",
         difficulty="intermediate", datasets=["mind"], tags=["freshness"], demo_mode="concept",
         summary="提升新内容曝光。"),
    dict(slug="ucb", name="UCB", name_en="Upper Confidence Bound", category="reranking",
         difficulty="advanced", datasets=["movielens-1m"], tags=["bandit"], demo_mode="concept",
         summary="多臂老虎机探索-利用。"),
    dict(slug="thompson-sampling", name="Thompson Sampling", name_en="Thompson Sampling", category="reranking",
         difficulty="advanced", datasets=["movielens-1m"], tags=["bandit"], demo_mode="concept",
         summary="贝叶斯采样探索。"),
    dict(slug="kg-rec", name="知识图谱推荐", name_en="Knowledge Graph Recommendation", category="advanced-topics",
         difficulty="expert", datasets=["lastfm"], tags=["KG"], demo_mode="concept",
         summary="利用实体关系增强推荐。"),
    dict(slug="multimodal-rec", name="多模态推荐", name_en="Multimodal Recommendation", category="advanced-topics",
         difficulty="expert", datasets=["amazon-reviews"], tags=["multimodal"], demo_mode="concept",
         summary="融合文本、图像等多模态表示。"),
    dict(slug="llm-rag-rec", name="LLM / RAG 推荐", name_en="LLM RAG Recommendation", category="advanced-topics",
         difficulty="expert", datasets=["mind"], tags=["LLM"], demo_mode="concept",
         summary="大模型 + 检索增强推荐。"),
    dict(slug="agentic-rs", name="Agentic RS", name_en="Agentic Recommender Systems", category="advanced-topics",
         difficulty="expert", datasets=["mind"], tags=["agent"], demo_mode="concept",
         summary="智能体编排的自主推荐系统。"),
    dict(slug="nfm", name="NFM", name_en="Neural Factorization Machines", category="ctr-ranking",
         difficulty="advanced", datasets=["criteo"], tags=["deep", "FM"], demo_mode="concept",
         summary="Bi-Interaction + MLP。"),
    dict(slug="autoint", name="AutoInt", name_en="AutoInt", category="ctr-ranking",
         difficulty="expert", datasets=["criteo"], tags=["attention"], demo_mode="concept",
         summary="Self-Attention 自动特征交叉。"),
]

CODE_SNIPPETS = {
    "usercf": '''def predict_usercf(user_idx, item_idx, matrix, sim, k=5):
    neighbors = top_k_similar_users(sim, user_idx, k)
    num, den = 0.0, 0.0
    for v, s in neighbors:
        if matrix[v, item_idx] > 0:
            num += s * matrix[v, item_idx]
            den += abs(s)
    return num / den if den else 0.0''',
    "itemcf": '''def predict_itemcf(user_idx, item_idx, matrix, sim, k=5):
    rated = np.where(matrix[user_idx] > 0)[0]
    neighbors = top_k_similar_items(sim, item_idx, k, rated)
    return weighted_sum(matrix[user_idx], sim[item_idx], neighbors)''',
    "funksvd": '''# 已移至原理章节「SGD 单步更新」''',
    "fm": '''interaction = 0.5 * np.sum(
    (emb_v.sum(axis=0))**2 - (emb_v**2).sum(axis=0)
)
score = sigmoid(w0 + linear + interaction)''',
    "lr": '''p_click = sigmoid(w @ one_hot(user, item) + b)''',
    "wide-deep": '''y = sigmoid(wide(x_cross) + mlp(concat(embeddings)))''',
    "din": '''attn = softmax(mlp(concat(h, a, h-a, h*a) for h in history))
user_vec = sum(attn * history)''',
    "lightgcn": '''E = weighted_sum(L^k @ E0 for k in range(K))
score = dot(E[user], E[item])''',
    "gbdt-lr": '''# 1) GBDT 拟合，提取叶子索引
leaves = gbdt.apply(X)  # shape (n, n_trees)
# 2) one-hot 叶子特征
X_leaf = OneHotEncoder().fit_transform(leaves)
# 3) LR 训练
lr.fit(X_leaf, y)''',
}


def detail_for(d: dict) -> dict:
    slug = d["slug"]
    cat = d["category"]
    custom = PRINCIPLES.get(slug, {})

    overview = custom.get("overview", d["summary"])
    chapters = custom.get("chapters", CATEGORY_TEMPLATES.get(cat, CATEGORY_TEMPLATES["baselines"]))
    formulas = custom.get("formulas", [
        {"title": "预测", "latex": r"\hat{y}=f_\theta(\mathbf{x})", "explanation": "模型学习特征到目标的映射。"}
    ])
    if "mermaid_flow" in custom:
        mermaid = custom["mermaid_flow"]
    else:
        mermaid = "flowchart TD\n  A[输入] --> B[模型]\n  B --> C[推荐列表]"
    architecture = custom.get("architecture_diagram")

    has_chapter_code = any(c.get("code") for c in chapters)
    if has_chapter_code:
        code_blocks: list[dict] = []
    else:
        code = CODE_SNIPPETS.get(slug, f"# 参考 ml/models/{slug}.py\n# {d['name_en']}")
        code_blocks = (
            [
                {
                    "language": "python",
                    "title": "核心计算",
                    "code": code,
                    "file_ref": f"ml/models/{slug}.py" if slug in CODE_SNIPPETS else None,
                }
            ]
            if not code.strip().startswith("# 已移至")
            else []
        )

    flow_steps = [{"id": str(c["step"]), "label": c["title"], "description": c["body"][:80]} for c in chapters]

    return {
        **d,
        "intuition": overview,
        "overview": overview,
        "chapters": chapters,
        "use_cases": _use_cases(cat),
        "assumptions": _assumptions(cat),
        "formulas": formulas,
        "flow_steps": flow_steps,
        "mermaid_flow": mermaid,
        "architecture_diagram": architecture,
        "code_blocks": code_blocks,
        "related": _related(slug, cat),
        "complexity": _complexity(cat),
    }


def _use_cases(cat: str) -> list[str]:
    m = {
        "collaborative-filtering": ["电影评分推荐", "电商共购", "音乐收听"],
        "matrix-factorization": ["评分预测", "Embedding 预训练", "召回向量"],
        "ctr-ranking": ["广告 CTR", "信息流精排"],
        "sequential": ["会话推荐", "下一跳预测"],
        "graph": ["社交/二部图推荐"],
        "retrieval": ["双塔召回", "向量检索"],
    }
    return m.get(cat, ["通用推荐"])


def _assumptions(cat: str) -> list[str]:
    m = {
        "collaborative-filtering": ["用户历史行为反映偏好", "存在可计算的相似用户或物品"],
        "matrix-factorization": ["偏好可由低维隐因子解释"],
        "ctr-ranking": ["特征与点击存在可学习关系"],
    }
    return m.get(cat, ["历史交互可预测未来偏好"])


def _related(slug: str, cat: str) -> list[str]:
    rel = {
        "usercf": ["itemcf", "funksvd", "bpr"],
        "itemcf": ["usercf", "funksvd"],
        "funksvd": ["svd-plus-plus", "bpr", "neumf"],
        "fm": ["ffm", "deepfm", "lr"],
        "wide-deep": ["deepfm", "dcn"],
        "din": ["dien", "sasrec"],
        "lightgcn": ["ngcf", "bpr"],
    }
    return rel.get(slug, ["popular", "lr"])


def _complexity(cat: str) -> str:
    m = {
        "collaborative-filtering": "相似度 O(n²) 或采样近似",
        "matrix-factorization": "O(epochs × nnz × k)",
        "ctr-ranking": "O(batch × 特征数)",
    }
    return m.get(cat, "随数据规模增长")


def main() -> None:
    ALGOS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = {
        "algorithms": [
            {k: d[k] for k in ("slug", "name", "name_en", "category", "difficulty", "datasets", "tags", "demo_mode", "summary")}
            for d in DEFINITIONS
        ]
    }
    (CONTENT / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    for d in DEFINITIONS:
        (ALGOS_DIR / f"{d['slug']}.json").write_text(
            json.dumps(detail_for(d), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"Generated {len(DEFINITIONS)} algorithms")


if __name__ == "__main__":
    main()
