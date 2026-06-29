"""Supplementary principle content merged into PRINCIPLES via principle_content.py."""

from __future__ import annotations

PRINCIPLES_EXTRA: dict[str, dict] = {
    "svd": {
        "overview": "传统 SVD 是完整矩阵的低秩分解：R = UΣV^T。推荐场景下评分矩阵 96% 以上是空白，必须先「编造」缺失值才能做 SVD——这正是它不适合工业推荐、却适合理解 FunkSVD 为何诞生的原因。",
        "architecture_diagram": """flowchart TB
  subgraph problem [推荐中的困境]
    sparse["稀疏 R: 96% 格子为空"]
    dense["SVD 要求稠密矩阵"]
  end
  sparse -->|"填均值/0"| fake["补全后的 R̂"]
  fake --> svd["numpy.linalg.svd"]
  svd --> factors["U_k Σ_k V_k^T"]
  factors --> warn["补全偏差进入分解结果"]
  sparse -->|"不填缺失"| funksvd["FunkSVD: 只在已知格子上优化"]""",
        "chapters": [
            {
                "step": 1,
                "title": "SVD 在完整矩阵上做什么",
                "body": "任意 m×n 矩阵 R 可分解为 R = U Σ V^T。U 的列是左奇异向量（用户侧基），V 的行是右奇异向量（物品侧基），Σ 对角线上的 σ₁ ≥ σ₂ ≥ … 表示各维「能量」大小。\n\n取前 k 个奇异值得到 R_k = U_k Σ_k V_k^T，这是 Frobenius 范数意义下的最优 k 秩近似（Eckart–Young 定理）：在所有秩不超过 k 的矩阵里，R_k 与 R 的整体差异最小。",
                "latex": {
                    "title": "截断 SVD",
                    "latex": r"R \approx U_k \Sigma_k V_k^\top = \underbrace{(U_k\sqrt{\Sigma_k})}_{P}\underbrace{(\sqrt{\Sigma_k} V_k^\top)}_{Q^\top}",
                    "explanation": "奇异值吸收进 P、Q 后，形式与矩阵分解 R ≈ PQ^T 一致——这是 MF 的线性代数起源。",
                },
                "diagram": """flowchart LR
  R["m×n 完整矩阵 R"] --> svd["SVD 分解"]
  svd --> Uk["U_k (m×k)"]
  svd --> Sk["Σ_k (k×k)"]
  svd --> Vk["V_k^T (k×n)"]
  Uk --> approx["R_k = U_k Σ_k V_k^T"]""",
            },
            {
                "step": 2,
                "title": "推荐矩阵为什么不是「完整矩阵」",
                "body": "MovieLens 1M：6040 用户 × 3883 电影 ≈ 2340 万格，只有约 100 万条评分，密度约 4%。空白格不是「0 分」，而是「没看过 / 没评」——含义与低分完全不同。\n\nnumpy.linalg.svd(R) 要求 R 每个元素都是实数。真实推荐数据必须先处理缺失，才能调用 SVD。",
                "diagram": """flowchart TD
  real["真实 R: 稀疏"] --> choice{"如何处理空白?"}
  choice -->|"填全局均值"| mean["每格都有数 → 可 SVD"]
  choice -->|"填 0"| zero["暗示未看=讨厌 → 可 SVD"]
  choice -->|"不填"| mf["FunkSVD / ALS"]""",
            },
            {
                "step": 3,
                "title": "填缺失值如何扭曲协同信号",
                "body": "假设某用户只给看过的电影打 4–5 星。若空白格填全局均值 3.5，这一行会突然出现大量「比真实偏好低」的假评分，SVD 会把这些假低分当真，拉低该用户的隐向量。\n\n填 0 更糟：未交互被当成强烈不喜欢，分解结果会向「用户讨厌大部分电影」偏移。两种填法都会把人为噪声写进 U、V，学到的因子反映的是补全策略，而非真实偏好。",
            },
            {
                "step": 4,
                "title": "与 FunkSVD 的目标有何不同",
                "body": "对补全后的稠密矩阵做 SVD，等价于在所有 m×n 个格子上最小化平方误差——包括你编造的那 96% 假数据。\n\nFunkSVD 的目标函数只对真实观测集合 K 求和，缺失位置既不参与损失，也不被当成 0。这是推荐工业界弃用「先填再 SVD」、改用 SGD/ALS 的直接原因：优化目标与业务数据生成过程一致。",
                "latex": {
                    "title": "两种目标对比",
                    "latex": r"\underbrace{\|R_{\text{imputed}}-PQ^\top\|_F^2}_{\text{填缺失后 SVD 近似优化全矩阵}} \quad\text{vs.}\quad \underbrace{\sum_{(u,i)\in\mathcal{K}}(r_{ui}-\hat{r}_{ui})^2}_{\text{FunkSVD 只优化已知评分}}",
                    "explanation": "左：假数据参与优化；右：只对用户真实打分的格子负责。",
                },
            },
            {
                "step": 5,
                "title": "教学演示：稠密 toy 矩阵上的 SVD",
                "body": "下面代码展示 SVD 在「没有缺失」的小矩阵上如何工作：取前 k 个奇异值重构。注意 np.linalg.svd 的输入必须是稠密的——这正是推荐场景的问题所在。学完这里后，下一算法 FunkSVD 解决的就是「稀疏、不填缺失」的版本。",
                "code": {
                    "title": "稠密矩阵上的截断 SVD（教学用）",
                    "language": "python",
                    "code": """import numpy as np

# 玩具评分矩阵：3 用户 × 4 电影，无缺失（真实推荐里几乎不可能）
R = np.array([
    [5., 3., 0., 1.],
    [4., 0., 0., 1.],
    [1., 1., 0., 5.],
])

k = 2  # 保留 2 个奇异值 → 2 维隐空间
U, sigma, Vt = np.linalg.svd(R, full_matrices=False)

# 截断重构：R ≈ U_k @ diag(σ_k) @ V_k^T
R_approx = (U[:, :k] * sigma[:k]) @ Vt[:k, :]
# U[:,:k] 可看作用户隐向量，Vt[:k,:].T 可看作物品隐向量
# ⚠️ 推荐数据若先填缺失再跑这段，结果会被补全策略污染""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
}
