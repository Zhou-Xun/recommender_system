"""SVD-depth principle content for CTR / feature-crossing algorithms."""

from __future__ import annotations

BATCH_CTR: dict[str, dict] = {
    "lr": {
        "overview": "逻辑回归是 CTR 预估的工业基线：把用户、物品、上下文等离散特征 one-hot 成稀疏向量，线性加权后过 sigmoid 得到点击概率，用 LogLoss 训练。理解 LR 是掌握 FM、Wide&Deep 等后续模型的前提。",
        "architecture_diagram": """flowchart TB
  subgraph input [稀疏输入]
    uid[user_id]
    iid[item_id]
    ctx[context: hour/device]
  end
  subgraph encode [One-Hot 编码]
    uid --> x["x ∈ R^d, d≈10^7"]
    iid --> x
    ctx --> x
  end
  x --> dot["w^T x + b"]
  dot --> sig["σ(·)"]
  sig --> p["P(click)"]""",
        "chapters": [
            {
                "step": 1,
                "title": "从评分到点击：CTR 问题定义",
                "body": "工业推荐里大量场景只有「点击 / 未点击」二值标签，而非 1–5 星评分。Criteo 展示日志中每条样本是一次广告曝光：用户是否点击 banner。MovieLens 教学演示常把 rating≥4 二值化为「喜欢/不喜欢」，把推荐问题转成点击率预估。\n\n目标：给定特征向量 x，预测 P(y=1|x)，即用户点击（或转化）的概率。LR 输出天然落在 (0,1)，可直接当概率用，也便于与业务 ROI 对齐。",
                "latex": {
                    "title": "CTR 二分类",
                    "latex": r"y\in\{0,1\},\quad \hat{p}=\sigma(\mathbf{w}^\top\mathbf{x}+b)",
                    "explanation": "y=1 表示点击；σ 为 sigmoid，把线性分数压到概率区间。",
                },
            },
            {
                "step": 2,
                "title": "稀疏特征与 One-Hot 编码",
                "body": "Criteo 有 39 个类别域（用户 ID、已安装 App、广告位等），每个域可能有百万级取值。不能直接把 ID 当连续数——ID=10001 与 10002 没有大小关系。标准做法：每个特征取值映射到全局词典中的一个维度，样本只在对应位置置 1，其余为 0，得到极度稀疏的 x。\n\nMovieLens 示例：user_id=42 → 第 42 维为 1；item_id= Titanic → 第 |U|+k 维为 1；gender=M → 再占一维。一条样本通常只有几十个非零元素，但向量总长可达千万。LR 的 w 与 x 同维，只更新 x 中非零位置对应的权重，这是稀疏训练能跑通的关键。",
                "diagram": """flowchart LR
  raw["user=42, item=7, genre=Action"] --> hash["特征哈希 / 词典"]
  hash --> sparse["x: 仅 3 个位置为 1"]
  sparse --> w["w: 同维稀疏向量"]""",
            },
            {
                "step": 3,
                "title": "Sigmoid 与 LogLoss：为什么不用 MSE",
                "body": "线性回归输出 (−∞,+∞)，无法解释为概率。Sigmoid σ(z)=1/(1+e^{−z}) 把 z 单调映射到 (0,1)。z 很大时 ŷ→1，z 很负时 ŷ→0，中间 S 形过渡。\n\n训练用对数损失（LogLoss / 交叉熵），而非均方误差：−[y log ŷ + (1−y) log(1−ŷ)]。MSE 在 ŷ 接近 0/1 时梯度消失，且对离群点击不鲁棒。LogLoss 的梯度 ∝ (ŷ−y)，正样本被低估时梯度大，推动 w 快速修正——适合点击率通常只有 1%–5% 的极度不平衡场景。",
                "latex": {
                    "title": "LogLoss",
                    "latex": r"\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log\hat{p}_i+(1-y_i)\log(1-\hat{p}_i)\right]",
                    "explanation": "最小化 LogLoss 等价于极大似然估计 Bernoulli 分布。",
                },
            },
            {
                "step": 4,
                "title": "LR 的能力边界：无法自动学交叉",
                "body": "LR 假设 logit 是特征的线性组合：每个特征独立贡献 log-odds。但 CTR 里大量信号来自组合——「年轻用户 × 游戏类广告」「晚间 × 视频 App」的点击率远高于各自主效应之和。\n\n要捕捉组合，必须人工构造交叉特征 x_i·x_j（或哈希交叉），再让 LR 学 w_ij。Criteo 有 C(39,2) 量级域对，全做显式交叉不现实。这正是 Poly2、FM、GBDT+LR 等模型要解决的问题。先掌握 LR 的线性基线，才能理解后续「自动交叉」的价值。",
            },
            {
                "step": 5,
                "title": "训练与评估：SGD 与 AUC",
                "body": "百万维稀疏特征下，批量梯度下降不可行。随机梯度下降（SGD）每次取 mini-batch，只更新 x 中非零维的 w_i：w_i ← w_i − η·(ŷ−y)·x_i。配合 L2 正则防止某些 ID 过拟合。\n\n离线评估：AUC（ROC 曲线下面积）衡量排序能力——随机抽一条正样本和一条负样本，模型给正样本更高分的概率。CTR 场景正样本稀少，AUC 比准确率更有意义。校准（calibration）则检查预测概率是否与实际点击率一致。",
                "code": {
                    "title": "稀疏 LR 单步 SGD（教学用）",
                    "language": "python",
                    "file_ref": "ml/models/lr.py",
                    "code": """import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

# x: {feature_index: 1.0} 稀疏字典；w 同结构或稠密数组
def lr_predict(w, b, x_sparse):
    z = b + sum(w.get(i, 0.0) * v for i, v in x_sparse.items())
    return sigmoid(z)

def lr_sgd_step(w, b, x_sparse, y, lr=0.01, reg=1e-6):
    p = lr_predict(w, b, x_sparse)
    err = p - y  # LogLoss 对 logit 的梯度
    for i, v in x_sparse.items():
        w[i] = w.get(i, 0.0) - lr * (err * v + reg * w.get(i, 0.0))
    b -= lr * err
    return w, b""",
                },
            },
            {
                "step": 6,
                "title": "工业部署：为何 LR 仍是重要基线",
                "body": "LR 可解释（看 w_i 正负）、训练快、在线更新成熟（FTRL）。任何新模型上线前都应与 LR 比 AUC 和延迟。Google Play 的 Wide&Deep 保留 Wide 线性通路；Facebook GBDT+LR 第二阶段仍是 LR。\n\n局限：无自动交叉、对罕见组合泛化差。下一章 Poly2 尝试暴力二阶交叉，再下一章 FM 用分解技巧解决参数爆炸——这是 CTR 特征交叉演进的主线。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "poly2": {
        "overview": "Poly2 在逻辑回归基础上为每对特征 (i,j) 显式学习交叉权重 w_ij，是理解 FM「因子分解」之前必须经历的暴力方案：参数 O(n²)、稀疏组合无法泛化。",
        "architecture_diagram": """flowchart TB
  x["稀疏 x: n 个活跃特征"] --> linear["一阶: Σ w_i x_i"]
  x --> pairs["二阶: 所有 (i,j) 对 x_i x_j"]
  linear --> sum["logit"]
  pairs --> wij["每对独立 w_ij"]
  wij --> sum
  sum --> sig["σ → CTR"]""",
        "chapters": [
            {
                "step": 1,
                "title": "二阶多项式：显式交叉项",
                "body": "Poly2 模型在 LR 的线性项之外，加入所有特征对的乘积项 x_i x_j（通常 i<j）。当 x 是 one-hot 时，x_i x_j=1 仅当特征 i 与 j 同时出现——等价于「组合特征」是否激活。\n\n例如 Criteo 中「已安装 App_A」与「曝光广告类别=游戏」同时出现时，对应交叉项为 1，模型学习该组合的额外 log-odds 偏移 w_ij。这比人工枚举部分交叉更系统，但仍是对每一对组合单独设参。",
                "latex": {
                    "title": "Poly2 模型",
                    "latex": r"\hat{y}=\sigma\!\left(w_0+\sum_i w_i x_i+\sum_{i<j}w_{ij}x_i x_j\right)",
                    "explanation": "w_ij 是特征 i 与 j 共现时的交叉权重；one-hot 下 x_i x_j 为 0 或 1。",
                },
            },
            {
                "step": 2,
                "title": "参数爆炸：Criteo 尺度下的数字",
                "body": "设活跃特征维度 n≈10^6（哈希后词典大小），二阶项数量 C(n,2)≈5×10^11。即使只存非零 w_ij，绝大多数配对在训练集中从未共现——梯度从未触及，w_ij 保持初值 0 或随机噪声。\n\n存储亦不可行：float32 的 10^11 参数需约 400GB 内存。工业界不会直接训练全量 Poly2，但它揭示了核心矛盾：我们需要交叉，但不能为每个组合单独存参数。",
            },
            {
                "step": 3,
                "title": "稀疏共现：学不到的组合",
                "body": "训练集有 10^8 条 Criteo 样本，看似很多，但分散到 10^12 级组合空间仍极度稀疏。「用户 u 从未与广告位 p 组合出现」时 w_up 无观测；测试时该组合出现，预测只能依赖主效应 w_u、w_p，无法捕捉交互。\n\n更糟的是过拟合：某对组合在训练集出现 3 次且全点击，w_ij 会飙到极大正值，测试集泛化崩溃。Poly2 没有低秩或共享结构来「借」其他组合的信息。",
            },
            {
                "step": 4,
                "title": "与 LR、哈希交叉的关系",
                "body": "工程上常用「哈希交叉」折中：把 (field_A, field_B) 哈希到固定桶，等价于随机合并大量 w_ij，参数从 O(n²) 降到 O(B)。这是 Poly2 的近似，仍无泛化到未见桶外组合的能力。\n\nFM 的洞见：不存 w_ij 本身，而令 w_ij=⟨v_i,v_j⟩，用 k 维隐向量共享参数。一个特征在与多种其他特征交叉时共同塑造 v_i，从而对未见配对也能给出非零交叉分数。",
            },
            {
                "step": 5,
                "title": "教学意义：FM 的动机",
                "body": "Poly2 回答「交叉有用」；FM 回答「如何可扩展地学交叉」。理解 Poly2 的失败，才能体会因子分解不是数学技巧，而是稀疏高维场景下的必需结构。\n\n在 MovieLens 二值化 CTR 任务上，若只对 user×item 做 Poly2，参数量 O(|U|·|I|) 仍过大；FM 把每侧压到 k 维，是同一思路的延续。",
                "latex": {
                    "title": "从 Poly2 到 FM",
                    "latex": r"w_{ij}\approx\langle\mathbf{v}_i,\mathbf{v}_j\rangle,\quad |\{\mathbf{v}_i\}|=O(nk)\ll O(n^2)",
                    "explanation": "用低秩内积近似交叉权重矩阵，参数从平方降到线性×k。",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "fm": {
        "overview": "因子分解机（FM）在 LR 一阶效应之上，用隐向量内积 ⟨v_i,v_j⟩ 自动学习二阶特征交叉，通过 O(kn) 求和技巧避免显式遍历特征对，是 Criteo CTR 竞赛与工业界的经典模型。",
        "architecture_diagram": """flowchart TB
  x["稀疏特征 x"] --> linear["一阶 Σ w_i x_i"]
  x --> emb["每特征 k 维 v_i"]
  emb --> cross["二阶: 0.5Σ_f((Σ v_if x_i)² - Σ v_if² x_i²)"]
  linear --> logit["logit"]
  cross --> logit
  logit --> sig["σ → CTR"]""",
        "chapters": [
            {
                "step": 1,
                "title": "LR 的局限：组合信号从哪来",
                "body": "逻辑回归里「年轻」和「动作片」各有独立权重，但「年轻且看动作片」的 CTR 跃升需要 w_{年轻,动作} 交叉项。LR 不会自动发现——必须工程师构造特征积或哈希桶。\n\nCriteo 39 个域两两交叉尚可手工，三阶以上组合爆炸。我们需要模型自动学习任意二阶交互，且对训练中未共现的配对也能预测。FM 的设计目标即：保持 LR 的可扩展性，同时内置可泛化的二阶交叉。",
            },
            {
                "step": 2,
                "title": "Poly2 回顾：为何需要分解",
                "body": "Poly2 为每对 (i,j) 存 w_ij，参数 O(n²)，稀疏共现下绝大多数 w_ij 学不到。FM 假设交叉权重矩阵 W 低秩：W≈VV^T，即 w_ij=⟨v_i,v_j⟩，每个特征只需 k 维隐向量（k 通常 4–64）。\n\n直觉：v_i 的每一维可看作 latent 交叉因子。特征 i 与不同 j 交叉时共享同一 v_i，从未共现的 (i,j') 仍可通过 v_i、v_j' 的内积得到预测——这是「泛化到未见组合」的来源。",
                "latex": {
                    "title": "FM 完整形式",
                    "latex": r"\hat{y}=\sigma\!\left(w_0+\sum_i w_i x_i+\sum_{i<j}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_i x_j\right)",
                    "explanation": "前两项同 LR；第三项用内积替代 Poly2 的 w_ij。",
                },
            },
            {
                "step": 3,
                "title": "因子分解技巧：w_ij = ⟨v_i, v_j⟩",
                "body": "展开内积：⟨v_i,v_j⟩=Σ_{f=1}^k v_{i,f} v_{j,f}。交叉项变为 Σ_{i<j} x_i x_j Σ_f v_{i,f} v_{j,f}。交换求和顺序后，可写成每维 f 上的平方差形式——无需枚举 O(n²) 特征对。\n\n对 one-hot 稀疏 x，只有活跃特征参与求和；实现时对每个非零 x_i 累加 v_i，再按维度 f 做 (sum_f)²−sum(v²) 运算，总复杂度 O(k·nnz)，nnz 为样本非零特征数。",
                "latex": {
                    "title": "等价变换",
                    "latex": r"\sum_{i<j}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_i x_j=\frac{1}{2}\sum_{f=1}^{k}\left[\left(\sum_i v_{i,f}x_i\right)^2-\sum_i v_{i,f}^2 x_i^2\right]",
                    "explanation": "右边只需对活跃特征各遍历一次，是 FM 工程可行的核心。",
                },
            },
            {
                "step": 4,
                "title": "O(kn) 推导直觉：一次遍历算完交叉",
                "body": "朴素实现二重循环特征对：O(n²)。利用公式 0.5·Σ_f[(Σ_i v_{i,f}x_i)² − Σ_i(v_{i,f}x_i)²]：先对每个活跃 i 把 v_i·x_i 加到 k 维累加器 sum_vec 和 sum_sq，再 interaction = 0.5·Σ_f(sum_vec_f² − sum_sq_f)。\n\nCriteo 单样本 nnz≈39，k=16 时交叉项只需几百次浮点运算。对比 Poly2 的 10^12 参数，FM 参数量 O(nk) 可轻松装入内存，且 GPU/CPU 批训练成熟。",
                "diagram": """flowchart LR
  sparse["活跃特征列表"] --> acc["累加 Σ v_i x_i  per dim f"]
  acc --> sq["(Σ)² − Σ(v²)"]
  sq --> half["× 0.5 = interaction"]""",
            },
            {
                "step": 5,
                "title": "训练：LogLoss + SGD 与初始化",
                "body": "CTR 任务对 FM 输出过 sigmoid，用 LogLoss 端到端训练 w、v。SGD 时交叉项对 v_i 的梯度依赖其他活跃特征的 v_j，需对样本内所有非零特征对贡献累加——利用上述闭式公式可高效算梯度。\n\n实践：v 用小随机值初始化（如 N(0,0.01)），w 同 LR；L2 正则同时约束 w 与 v。MovieLens 二值 CTR 上 FM 通常显著优于纯 LR；Criteo 上 FM 是强基线，再往后 DeepFM 在其上叠 DNN。",
                "latex": {
                    "title": "FM + LogLoss",
                    "latex": r"\min_{\mathbf{w},\mathbf{V}}\sum_{(\mathbf{x},y)}\mathrm{LogLoss}\!\left(y,\;\sigma\!\left(w_0+\mathbf{w}^\top\mathbf{x}+\mathrm{FM}_{\mathrm{cross}}(\mathbf{x})\right)\right)+\lambda\|\mathbf{V}\|_F^2",
                    "explanation": "FM_cross 为 O(kn) 二阶项；与 LR 共享同一 sigmoid 头。",
                },
            },
            {
                "step": 6,
                "title": "代码：交互项实现",
                "body": "下面代码展示 FM 二阶项的核心计算：输入为当前样本活跃特征的 embedding 矩阵 emb_v（shape: nnz × k），输出标量 interaction。线性项 w·x 与 sigmoid 与 LR 相同。\n\n注意 emb_v 行顺序对应活跃特征，x_i 在 one-hot 下为 1 故省略。该写法与 xDeepFM、DeepFM 的 FM 分支一致。",
                "code": {
                    "title": "FM 二阶交叉项（O(kn)）",
                    "language": "python",
                    "file_ref": "ml/models/fm.py",
                    "code": """import numpy as np

def fm_interaction(emb_v):
    \"\"\"emb_v: (nnz, k) 当前样本活跃特征的隐向量\"\"\"
    # sum_pool[f] = Σ_i v_{i,f}
    sum_pool = emb_v.sum(axis=0)
    sum_sq = (emb_v ** 2).sum(axis=0)
    # 0.5 * Σ_f [ (Σ v_if)^2 - Σ v_if^2 ]
    interaction = 0.5 * np.sum(sum_pool ** 2 - sum_sq)
    return interaction

def fm_predict(w0, w, emb_v, x_indices):
    linear = w0 + sum(w[i] for i in x_indices)
    score = linear + fm_interaction(emb_v)
    return 1.0 / (1.0 + np.exp(-score))""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "ffm": {
        "overview": "Field-aware Factorization Machine（FFM）为每个特征按「对方域」维护多份隐向量，使 user×ad 与 user×context 使用不同交叉空间，在 Criteo 等多域广告数据上比 FM 更精细，代价是参数量 O(nfk)。",
        "architecture_diagram": """flowchart TB
  subgraph fields [特征域]
    f1["field: User"]
    f2["field: Ad"]
    f3["field: Context"]
  end
  f1 --> v12["v_user→Ad"]
  f2 --> v21["v_ad→User"]
  f1 --> v13["v_user→Ctx"]
  cross["⟨v_user→Ad, v_ad→User⟩"] --> out["CTR"]
  v12 --> cross
  v21 --> cross""",
        "chapters": [
            {
                "step": 1,
                "title": "Field 概念：同一域 vs 不同域",
                "body": "Criteo 特征分属不同语义域（field）：用户侧（性别、历史 App）、广告侧（创意 ID、类目）、上下文（时段、设备）。FM 每个特征只有一份 v_i，与任何 j 交叉都用同一向量——隐含「交叉方式应一致」的强假设。\n\n实际上 user×ad 的协同模式与 user×hour 的时段模式完全不同。FFM 引入 field 标签 f(i)，交叉 (i,j) 时 i 使用针对域 f(j) 的向量 v_{i,f(j)}，j 使用 v_{j,f(i)}，实现域感知的交叉。",
            },
            {
                "step": 2,
                "title": "域感知向量：为何要多套 embedding",
                "body": "特征 i 属于域 f_i。当 i 与 j（域 f_j）交叉时，用 ⟨v_{i,f_j}, v_{j,f_i}⟩，而非 FM 的 ⟨v_i,v_j⟩。即同一用户 ID 在与「广告域」交叉时一套表示，与「上下文域」交叉时另一套。\n\n参数量：n 个特征、f 个 field、k 维，最坏 O(nfk)。Criteo f=39，k=4–8 仍可接受；竞赛冠军方案常用 FFM + 工程裁剪（只交叉部分域对）。",
                "latex": {
                    "title": "FFM 二阶项",
                    "latex": r"\sum_{f_1=1}^{F}\sum_{f_2=f_1+1}^{F}\sum_{i\in\mathcal{F}_{f_1}}\sum_{j\in\mathcal{F}_{f_2}}\langle\mathbf{v}_{i,f_2},\mathbf{v}_{j,f_1}\rangle x_i x_j",
                    "explanation": "特征 i 用域 f_2 的向量与 j 交叉；j 用域 f_1 的向量与 i 交叉。",
                },
            },
            {
                "step": 3,
                "title": "复杂度 O(nfk) 与训练",
                "body": "FFM 失去 FM 的 O(kn) 全局闭式——不同 field 对需分别累加，实现上按域对组织循环。训练仍用 LogLoss + SGD；负采样与 field 平衡在 Criteo 上很重要。\n\n内存：user_id 类高基数特征在 f 个 field 上有 f 份 k 维向量，存储是 FM 的 f 倍。工业界部分场景用「只对关键域对开 FFM、其余用 FM」折中。",
            },
            {
                "step": 4,
                "title": "Criteo 示例：哪些域该交叉",
                "body": "强信号常来自 Ad×User-history、Ad×Site/App、Context×Ad。全 39 域两两 FFM 仍贵，实践中用领域知识筛 domain pair，或对低基数域全交叉、高基数 ID 域哈希降维后再 FFM。\n\n相对 FM，FFM 在 Criteo AUC 常提升 0.001–0.003（绝对值），在百亿流量下收益显著，故曾长期是竞赛标配。",
            },
            {
                "step": 5,
                "title": "与 FM、DeepFM 的选型",
                "body": "FM：快、省、泛化好，适合基线与资源紧场景。FFM：多域广告 CTR 精度更高，成本 O(nfk)。DeepFM：用共享 embedding + DNN 学高阶非线性，部分替代 FFM 的精细二阶。\n\n理解 FFM 后，Field 思想也出现在 AutoInt（域为 token）、xDeepFM（field-wise embedding 矩阵）等模型中。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "gbdt-lr": {
        "overview": "GBDT+LR（Facebook, 2014）是两阶段 CTR 经典：GBDT 通过树分裂路径自动发现特征组合，将每棵树到达的叶子编号 one-hot 后作为新特征训练 LR，在 Criteo 上有效缓解线性模型无法学高阶交叉的问题。",
        "architecture_diagram": """flowchart TB
  subgraph input [原始输入]
    x1[用户特征]
    x2[广告特征]
    x3[上下文特征]
  end
  subgraph gbdt [阶段一: GBDT 特征组合]
    t1[树1: age>25 ∧ city=BJ]
    t2[树2: app=A ∧ hour=night]
    t3[树K: ...]
  end
  subgraph lr [阶段二: LR 稀疏线性]
    leaf[叶子索引 one-hot]
    linear[Logistic Regression]
  end
  x1 --> t1
  x2 --> t1
  x3 --> t2
  t1 --> leaf
  t2 --> leaf
  t3 --> leaf
  leaf --> linear
  linear --> y[CTR 概率]""",
        "chapters": [
            {
                "step": 1,
                "title": "LR 的交叉特征困境",
                "body": "逻辑回归只能对人工构造的交叉特征（如「性别×品类」）学习权重。Criteo 特征维度上亿时，绝大多数组合从未出现，w_ij 无法估计。\n\nGBDT 的思路：让树的分裂路径隐式表达「若干特征同时满足某条件」这一组合——无需显式枚举交叉对。",
            },
            {
                "step": 2,
                "title": "GBDT 如何产生组合特征",
                "body": "每棵回归树从根到叶的路径对应一组 if-else 规则。例如根分裂 C14>0.5（某 App 已安装），左子再分裂 C20=3（广告类目），则到达某叶子的样本满足「已装 App ∧ 类目=3」。\n\n不同树捕捉不同组合；K 棵树产生 K 个离散区域（叶子 ID）。GBDT 用加法模型拟合残差，每棵新树专注前序未拟合好的样本子集。",
                "latex": {
                    "title": "GBDT 加法模型",
                    "latex": r"F(x)=\sum_{m=1}^{M}\eta f_m(x),\quad f_m\in\mathcal{F}",
                    "explanation": "每棵树 f_m 拟合负梯度；η 为学习率，M 为树棵数。",
                },
                "diagram": """flowchart TD
  root[根: feature_1 > θ?] -->|是| n1[feature_5 = A?]
  root -->|否| n2[feature_3 < θ?]
  n1 -->|是| leaf1[叶子 #12]
  n2 -->|否| leaf2[叶子 #37]""",
            },
            {
                "step": 3,
                "title": "叶子索引 → LR 输入",
                "body": "对每条样本，记录它在每棵树上落入的叶子编号，拼成向量 [ℓ₁, ℓ₂, …, ℓ_K]，再 one-hot 成超高维稀疏向量 φ(x)。\n\nLR 学习 P(y=1|x)=σ(w^T φ(x)+b)：每个叶子区域对应一个权重——「落入树1叶子12 且树2叶子37」的区域若高点击，对应 w 分量大。等价于自动学习有效的离散特征组合。",
                "latex": {
                    "title": "叶子特征 + LR",
                    "latex": r"P(y=1|x)=\sigma\!\left(\mathbf{w}^\top \phi(x)+b\right),\quad \phi_k(x)=\mathbb{1}[\text{样本在第}k\text{棵树落入指定叶子}]",
                    "explanation": "φ(x) 为 K 棵树的叶子指示向量（可拼接或哈希）。",
                },
                "code": {
                    "title": "叶子编码 + LR 训练",
                    "language": "python",
                    "file_ref": "ml/models/gbdt-lr.py",
                    "code": """from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

# 阶段一：GBDT 在原始稀疏特征上训练（可用 libsvm 格式）
gbdt = GradientBoostingClassifier(n_estimators=50, max_depth=6)
gbdt.fit(X_train, y_train)

# 阶段二：提取叶子索引 → one-hot
leaves = gbdt.apply(X_train)  # shape (n_samples, n_trees)
enc = OneHotEncoder(sparse_output=True, handle_unknown='ignore')
X_leaf = enc.fit_transform(leaves)

lr = LogisticRegression(max_iter=1000, solver='lbfgs')
lr.fit(X_leaf, y_train)
# 预测：lr.predict_proba(enc.transform(gbdt.apply(X_test)))""",
                },
            },
            {
                "step": 4,
                "title": "为什么不用 GBDT 直接预测 CTR",
                "body": "GBDT 连续加树拟合残差，对稀疏高维 CTR 易过拟合，且百万级特征下在线更新困难。LR 层保持稀疏、可解释、易部署 FTRL；GBDT 离线训练一次、定期重训即可。\n\n工业常见变体：GBDT+FM、GBDT 叶子再进深度网络。GBDT+LR 的价值在于清晰展示「树 = 自动交叉特征生成器」。",
            },
            {
                "step": 5,
                "title": "与 FM / Deep 的关系",
                "body": "FM 用隐向量泛化二阶交叉；GBDT+LR 用树路径显式离散化高阶规则。DeepFM、xDeepFM 将 FM 与 DNN 端到端融合，减少两阶段信息损失。\n\n在 Criteo 上 GBDT+LR 曾是强基线；理解其两阶段流水线，有助于设计现代「交叉网络 + 深度」统一架构。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "wide-deep": {
        "overview": "Wide & Deep（Google, 2016）并行「记忆」与「泛化」两路：Wide 线性层 + FTRL 记住高频规则交叉，Deep 用 Embedding+MLP 泛化到未见组合，联合训练 CTR，是应用商店推荐的经典架构。",
        "architecture_diagram": """flowchart TB
  subgraph feat [输入]
    cat[类别特征 user/app/context]
    cross_feat[交叉特征 installed×impression]
  end
  subgraph wide [Wide 记忆通路]
    cross_feat --> wlin[Linear + FTRL]
  end
  subgraph deep [Deep 泛化通路]
    cat --> emb[Embedding 16~64维]
    emb --> h1[FC 256]
    h1 --> h2[FC 128]
    h2 --> hout[FC 1]
  end
  wlin --> add((+))
  hout --> add
  add --> sig[Sigmoid]
  sig --> ctr[CTR]""",
        "chapters": [
            {
                "step": 1,
                "title": "记忆 vs 泛化：两路缺一不可",
                "body": "「记忆」指记住训练集中频繁出现的特征组合——用户已安装 App A 时看到推荐 A 相关广告 CTR 极高。「泛化」指对罕见或未见过组合仍能合理预测——新用户、新广告、新交叉。\n\n纯 LR（Wide）记忆强但难泛化；纯 DNN 泛化强但可能欠拟合关键共现（梯度被稀释）。Wide&Deep 让两路 logit 相加，各擅所长。",
            },
            {
                "step": 2,
                "title": "Wide：交叉特征 + FTRL 稀疏学习",
                "body": "Wide 输入人工或哈希的交叉特征，如「installed_app=YouTube × impression_app=游戏」。维度极高、极度稀疏，适合 FTRL-Proximal 在线学习：L1 正则使无用交叉权重精确为 0，只保留有信号的规则。\n\nGoogle Play 场景中，Wide 记住「老用户+特定安装组合」的强规则；这类规则对收入敏感，不能全靠 DNN 黑盒拟合。",
                "latex": {
                    "title": "Wide 通路",
                    "latex": r"y_{\mathrm{wide}}=\mathbf{w}_{\mathrm{wide}}^\top\mathbf{x}_{\mathrm{cross}}",
                    "explanation": "x_cross 为显式/哈希交叉特征的稀疏向量；w 由 FTRL 更新。",
                },
            },
            {
                "step": 3,
                "title": "Deep：Embedding + MLP 泛化",
                "body": "类别特征（user_id、app_id、语言等）各查 k 维 embedding，拼接后送入多层全连接 + ReLU。DNN 通过共享 embedding 在相似用户/物品间迁移，对低频 ID 与新颖组合更鲁棒。\n\nDeep 不依赖人工交叉，低层神经元可学到非线性组合；但需要足够数据，且可解释性弱于 Wide 的显式规则。",
                "latex": {
                    "title": "Deep 通路",
                    "latex": r"y_{\mathrm{deep}}=\mathrm{MLP}\!\left([\mathbf{e}_1;\mathbf{e}_2;\ldots;\mathbf{e}_m]\right)",
                    "explanation": "各域 embedding 拼接后过 MLP 得到标量 logit。",
                },
            },
            {
                "step": 4,
                "title": "联合训练：一个 LogLoss，两路梯度",
                "body": "最终 P(click)=σ(y_wide + y_deep)。反向传播时 Wide 的 w 与 Deep 的 embedding、MLP 权重同时更新——Deep 学得不好时 Wide 可兜底，反之亦然。\n\n工程上可对 Wide 用 FTRL、对 Deep 用 Adam，学习率与正则分开调；导出时两路 logit 相加再 sigmoid。",
                "latex": {
                    "title": "Wide & Deep",
                    "latex": r"P(\mathrm{click})=\sigma\!\left(\mathbf{w}_{\mathrm{wide}}^\top\mathbf{x}_{\mathrm{wide}}+\mathrm{MLP}(\mathbf{x}_{\mathrm{deep}})\right)",
                    "explanation": "两路 logit 相加；联合最小化 LogLoss。",
                },
                "code": {
                    "title": "联合前向（PyTorch 示意）",
                    "language": "python",
                    "file_ref": "ml/models/wide-deep.py",
                    "code": """import torch
import torch.nn as nn

class WideDeep(nn.Module):
    def __init__(self, n_wide, field_dims, emb_dim=16, hidden=(256, 128)):
        super().__init__()
        self.wide = nn.Linear(n_wide, 1, bias=False)
        self.embeddings = nn.ModuleList([nn.Embedding(n, emb_dim) for n in field_dims])
        layers, d = [], emb_dim * len(field_dims)
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x_wide, x_deep):
        wide_out = self.wide(x_wide.float())  # (B, 1)
        embs = [emb(x_deep[:, i]) for i, emb in enumerate(self.embeddings)]
        deep_out = self.deep(torch.cat(embs, dim=1))
        return torch.sigmoid(wide_out + deep_out)""",
                },
            },
            {
                "step": 5,
                "title": "Criteo / MovieLens 上的实践要点",
                "body": "Criteo：Wide 用「用户历史点击过的广告商 × 当前广告商」等哈希交叉；Deep 用 39 域 embedding。MovieLens 二值 CTR：Wide 可设 user×item 哈希；Deep 用 user/item/genre embedding。\n\n评估除 AUC 外关注 serving 延迟：Wide 稀疏点积快，Deep 需 embedding 查表 + MLP。后续 DeepFM 将 FM 并入 Deep 侧，减少手工 Wide 特征工程。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "deepfm": {
        "overview": "DeepFM 将 FM 的二阶交叉与 DNN 的高阶非线性并行，两路共享同一套 field embedding，端到端 LogLoss 训练，在 Criteo CTR 上成为 FM 之后的标准强化版。",
        "architecture_diagram": """flowchart TB
  x[稀疏特征域] --> emb[共享 Embedding]
  emb --> fm[FM 二阶交叉]
  emb --> dnn[Deep MLP]
  fm --> add((+))
  dnn --> add
  add --> sig[Sigmoid CTR]""",
        "chapters": [
            {
                "step": 1,
                "title": "FM 与 DNN 各擅什么",
                "body": "FM 稳定学习一阶与二阶效应，O(kn) 可扩展，对稀疏 CTR 极友好。DNN 可拟合高阶非线性，但浅层若仅拼接 embedding，交叉信号需很多层才能涌现，数据不足时难训。\n\nDeepFM 动机：FM 分支显式保证二阶；DNN 分支专注三阶及以上；共享 embedding 避免两套表示不一致。",
            },
            {
                "step": 2,
                "title": "共享 Embedding：一套向量两路用",
                "body": "每个 field 的每个取值对应 k 维向量 v_i，同时送入 FM 交叉公式与 DNN 拼接输入。相对「FM 与 DNN 各用各的 embedding」，共享减少参数量，且梯度从两路回传共同塑造 v_i。\n\nCriteo 上 k=10–16 常见；高基数 ID 域可用 embedding 哈希或分区。",
                "latex": {
                    "title": "共享表示",
                    "latex": r"\mathbf{v}_i=\mathrm{Embed}(i),\quad y_{\mathrm{FM}}=f_{\mathrm{FM}}(\{\mathbf{v}_i\}),\quad y_{\mathrm{DNN}}=\mathrm{MLP}([\mathbf{v}_1;\ldots])",
                    "explanation": "同一 v_i 参与 FM 内积与 DNN 输入。",
                },
            },
            {
                "step": 3,
                "title": "FM 分量：低阶交叉",
                "body": "与标准 FM 相同：线性项 w·x 加 0.5·Σ_f[(Σ v_{i,f})²−Σ v_{i,f}²]。one-hot 下仅活跃域参与。FM 输出标量 y_FM（logit 分量，不过 sigmoid）。\n\n相对单独 FM，DeepFM 的 FM 路在联合训练中受 DNN 梯度影响，二阶与高阶可互补而非重复。",
            },
            {
                "step": 4,
                "title": "Deep 分量：高阶非线性",
                "body": "所有活跃 field 的 embedding 拼接为长向量，过 2–3 层 FC+ReLU+Dropout，输出 y_DNN。宽度 256–1024 视数据规模而定。\n\n注意：DNN 输入不含手工交叉，依赖 FM 路补足显式二阶，自身学残差中的高阶模式。",
            },
            {
                "step": 5,
                "title": "联合输出与训练",
                "body": "ŷ=σ(y_FM + y_DNN + w_0)。单 LogLoss 端到端；优化器常用 Adam；embedding 与 MLP 可用不同学习率。正则：L2 on embedding，Dropout on MLP。\n\nCriteo 公开 benchmark 上 DeepFM 常比 FM AUC 提升明显；训练成本高于 FM 但仍远低于全注意力结构。",
                "latex": {
                    "title": "DeepFM",
                    "latex": r"\hat{y}=\sigma\!\left(y_{\mathrm{FM}}+y_{\mathrm{DNN}}\right)",
                    "explanation": "两路 logit 相加再过 sigmoid。",
                },
                "code": {
                    "title": "DeepFM 前向核心",
                    "language": "python",
                    "file_ref": "ml/models/deepfm.py",
                    "code": """def deepfm_forward(embeddings, linear_part):
    # embeddings: list of (B, k) 每域一个
    stack = torch.stack(embeddings, dim=1)  # (B, n_field, k)
    # FM 二阶
    sum_sq = stack.sum(dim=1).pow(2).sum(dim=1)
    sq_sum = stack.pow(2).sum(dim=1).sum(dim=1)
    fm_second = 0.5 * (sum_sq - sq_sum)
    # Deep
    deep_in = stack.view(stack.size(0), -1)
    deep_out = mlp(deep_in).squeeze(-1)
    logit = linear_part + fm_second + deep_out
    return torch.sigmoid(logit)""",
                },
            },
            {
                "step": 6,
                "title": "与 Wide&Deep、xDeepFM 对比",
                "body": "Wide&Deep 需人工 Wide 交叉；DeepFM 用 FM 自动二阶，工程更省事。xDeepFM 用 CIN 显式高阶，比 DeepFM 的 MLP 交叉更可控。\n\n选型：数据少先 FM/DeepFM；要强二阶+深度默认 DeepFM；需显式高阶看 xDeepFM/DCN。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "dcn": {
        "overview": "Deep & Cross Network（DCN）用 Cross Network 在输入层显式做有界阶数特征交叉，与并行 MLP 拼接后预测 CTR；DCN-V2 用矩阵代替向量进一步提升表达能力。",
        "architecture_diagram": """flowchart TB
  x0[输入 x0] --> cross[Cross Network]
  x0 --> deep[Deep MLP]
  cross --> concat[拼接]
  deep --> concat
  concat --> y[CTR]""",
        "chapters": [
            {
                "step": 1,
                "title": "Cross Network 动机",
                "body": "DNN 需多层才能隐式学到特征交叉，且参数量大。DCN 设计专用交叉层：每层在原始输入 x₀ 上的交叉阶数 +1，L 层后最高达 L+1 阶，每层参数量 O(d)，d 为 embedding 拼接维度。\n\n适合 CTR 中「有界高阶交叉即可」的场景，比全连接更可解释、更省参。",
            },
            {
                "step": 2,
                "title": "交叉层递推：x_{l+1} = x₀ ⊙ (x_l^T w_l) + x_l",
                "body": "x₀ 为初始 embedding 拼接向量。第 l 层用标量权重 w_l 与 x_l 做内积得到标量，再与 x₀ 逐元素乘（⊙），加残差 x_l 得 x_{l+1}。\n\n关键：每项交叉都锚定在 x₀ 上——保证交叉特征始终是原始域的显式组合，而非深层黑盒变换。L 层后多项式阶数线性增长至 L+1。",
                "latex": {
                    "title": "DCN Cross 层（V1）",
                    "latex": r"\mathbf{x}_{l+1}=\mathbf{x}_0\odot(\mathbf{w}_l^\top\mathbf{x}_l)+\mathbf{x}_l",
                    "explanation": "⊙ 为逐元素乘；w_l 为第 l 层权重向量。",
                },
            },
            {
                "step": 3,
                "title": "Deep 并行与输出",
                "body": "另一路标准 MLP 处理同一 x₀，学习 Cross 难以表达的平滑非线性。最终把 Cross 输出 x_L 与 Deep 输出拼接，过线性层 + sigmoid 得 CTR。\n\n两路并行而非串行，避免 Cross 表示瓶颈限制 Deep；联合 LogLoss 训练。",
                "latex": {
                    "title": "DCN 输出",
                    "latex": r"\hat{y}=\sigma\!\left(\mathbf{w}^\top[\mathbf{x}_L;\mathbf{h}_{\mathrm{deep}}]+b\right)",
                    "explanation": "x_L 为 Cross 网络最后一层；h_deep 为 MLP 顶层。",
                },
            },
            {
                "step": 4,
                "title": "DCN-V2：矩阵交叉",
                "body": "DCN-V2 将 w_l^T x_l 推广为 W_l x_l（矩阵乘），表达力更强，成为工业落地首选。思想不变：x₀ ⊙ (W_l x_l) + x_l 的递推，交叉仍显式、阶数可控。\n\n相对 FM 仅二阶，DCN 用层数控制高阶；相对 MLP 参数更省且交叉可解释。",
                "latex": {
                    "title": "DCN-V2 Cross 层",
                    "latex": r"\mathbf{x}_{l+1}=\mathbf{x}_0\odot(\mathbf{W}_l\mathbf{x}_l+\mathbf{b}_l)+\mathbf{x}_l",
                    "explanation": "W_l 为 d×d 矩阵（可用低秩分解降参）。",
                },
            },
            {
                "step": 5,
                "title": "Criteo 实践与代码直觉",
                "body": "输入：各域 embedding 拼接为 x₀，维度 m·k。Cross 层数 2–4 常见；Deep 2–3 层 FC。注意 x₀ 维度过大时 W_l 需低秩或块对角近似。\n\n与 DeepFM 比：DeepFM 固定二阶 FM + DNN；DCN 用层数调节交叉阶数，无独立 FM 支路。",
                "code": {
                    "title": "Cross 层一步（V1）",
                    "language": "python",
                    "file_ref": "ml/models/dcn.py",
                    "code": """import torch

def cross_layer(x0, xl, wl):
    # x0, xl: (B, d); wl: (d, 1)
    cross_term = x0 * torch.matmul(xl, wl)  # (B, d)
    return cross_term + xl""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "xdeepfm": {
        "overview": "xDeepFM 用 Compressed Interaction Network（CIN）在向量级显式学习有界高阶特征交叉，与 DNN 并行输出 CTR，弥补 DeepFM 仅 FM 二阶、DNN 交叉隐式的不足。",
        "architecture_diagram": """flowchart TB
  emb[Embedding矩阵] --> cin[CIN 高阶交叉]
  emb --> dnn[DNN]
  cin --> add((+))
  dnn --> add
  add --> ctr[CTR]""",
        "chapters": [
            {
                "step": 1,
                "title": "CIN 动机：向量级 vs 标量级交叉",
                "body": "DCN 在拼接向量 x 上做标量权重的交叉；FM 在二阶用隐向量内积。CIN 在 embedding 矩阵 X⁰∈R^{m×k}（m 域、k 维）上逐层做「向量级」外积交互，保留每维信息，阶数随层数增长。\n\n目标：像 FM 一样显式，又能捕捉三阶及以上组合，且参数量可控。",
            },
            {
                "step": 2,
                "title": "向量级交互：X_h 的递推",
                "body": "第 h 层输入 X^{h−1} 与原始 X⁰ 做外积 ∘，在特征维上卷积/加权求和得到 X^h。直观：每一层把「上一层交叉结果」与「原始域向量」再交叉一次，阶数 +1。\n\n输出为各层 map 的 sum pooling 向量，再经线性层得 logit 分量。",
                "latex": {
                    "title": "CIN 一层（示意）",
                    "latex": r"X_h=\sum_{i=1}^{H_{h-1}}W_h^{i,*}\odot\left(X_{h-1}^i\circ X^0\right)",
                    "explanation": "∘ 为外积；⊙ 为沿特征维的加权；X^i 表示第 i 个特征图。",
                },
            },
            {
                "step": 3,
                "title": "压缩与复杂度控制",
                "body": "朴素外积会使宽度指数膨胀；CIN 用 conv1d 思想固定 H_h 个通道，每层参数量 O(k·H_{h−1}·H_h)。层数 2–3 即可达三–四阶交叉，适合 Criteo 39 域规模。\n\n相对 Poly2 的不可行，CIN 通过「压缩交互图」在表达力与算力间折中。",
            },
            {
                "step": 4,
                "title": "与 DNN 并行及 DeepFM 对比",
                "body": "xDeepFM 输出 ŷ=σ(y_CIN + y_DNN + y_linear)。CIN 管显式高阶，DNN 管残差非线性，线性项保一阶。\n\nDeepFM：FM 仅二阶；xDeepFM：CIN 可三阶以上。代价是 CIN 实现与调参更复杂，推理略慢。",
                "latex": {
                    "title": "xDeepFM",
                    "latex": r"\hat{y}=\sigma\!\left(y_{\mathrm{linear}}+y_{\mathrm{CIN}}+y_{\mathrm{DNN}}\right)",
                    "explanation": "三路 logit 相加。",
                },
            },
            {
                "step": 5,
                "title": "Criteo 训练要点",
                "body": "embedding k=10–16；CIN 层数 2、通道 64–128；DNN 与 DeepFM 类似。注意 batch norm / layer norm 稳定 CIN 训练。\n\n当 AUC 瓶颈在二阶以上交叉时，xDeepFM 相对 DeepFM 更有优势；若数据少，先试 DeepFM 防过拟合。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "ftrl": {
        "overview": "FTRL-Proximal 是适合高维稀疏 CTR 的在线优化算法：Follow-The-Regularized-Leader 框架 + L1 近端项产生精确稀疏权重，Google Wide&Deep 的 Wide 部分与大量广告 LR 系统采用 FTRL 增量更新。",
        "architecture_diagram": """flowchart LR
  stream[流式样本 x,y] --> grad[计算梯度 g_t]
  grad --> ftrl[FTRL-Proximal]
  ftrl --> sparse["稀疏 w: 大量 w_i=0"]
  sparse --> wide[Wide LR 推理]""",
        "chapters": [
            {
                "step": 1,
                "title": "在线 CTR：流式数据与增量更新",
                "body": "广告系统每秒百万曝光，样本流式到达，无法反复扫全量 epoch。需要来一条更一条的在线学习，且特征词典动态扩大（新 user_id、新创意）。\n\nSGD 可在线，但难以系统性产生稀疏解——百万维 w 中绝大多数应永久为 0（特征无效）。FTRL 专为「稀疏 + 在线」设计。",
            },
            {
                "step": 2,
                "title": "L1 稀疏：只要有效特征",
                "body": "L2 正则使权重小但 rarely 精确为零。L1（λ₁‖w‖₁）促大量 w_i=0，模型只保留对 LogLoss 有贡献的特征——对 Wide 交叉特征尤为重要：有效组合只是海量哈希桶中的一小部分。\n\nFTRL-Proximal 闭式处理 L1，无需次梯度近似，数值稳定。",
                "latex": {
                    "title": "带 L1 的优化目标",
                    "latex": r"\min_{\mathbf{w}}\sum_{t=1}^{T} g_t^\top \mathbf{w}+\frac{\lambda_2}{2}\|\mathbf{w}\|_2^2+\lambda_1\|\mathbf{w}\|_1",
                    "explanation": "g_t 为第 t 步次梯度；λ₁ 控制稀疏强度。",
                },
            },
            {
                "step": 3,
                "title": "Wide 组件：与 Wide&Deep 的关系",
                "body": "Google 用 FTRL 训练 Wide 通路的线性权重（含手工/哈希交叉）。Deep 通路用批量 Adam 离线训；Wide 在线追新规则。两路 logit 相加的结构不变，优化器分离。\n\nCriteo 离线实验也可用 FTRL 训 LR 基线，观察哪些交叉桶权重非零，指导特征工程。",
            },
            {
                "step": 4,
                "title": "FTRL 更新规则直觉",
                "body": "维护累积梯度 z 与二阶矩 n（类似 AdaGrad）。每步用 z 与正则项解近端问题得 w：|z_i|≤λ₁ 时 w_i=0，否则 w_i 与 z_i 符号相反且幅度由 z、n、λ₂ 决定。新特征首次出现时自动从 0 开始积累。\n\n实现需处理浮点与词典外特征；工业系统常配合特征过期淘汰。",
                "latex": {
                    "title": "FTRL-Proximal 权重（标准形式）",
                    "latex": r"w_i=-\frac{1}{\lambda_2+\frac{\beta+\sqrt{n_i}}{\alpha}}\cdot\left(\mathrm{sign}(z_i)\cdot\max\!\left(|z_i|-\lambda_1,0\right)\right)",
                    "explanation": "z_i 为累积梯度状态；n_i 为累积二阶信息；α,β 为学习率超参。",
                },
                "code": {
                    "title": "单特征 FTRL 更新（教学简化）",
                    "language": "python",
                    "file_ref": "ml/models/ftrl.py",
                    "code": """def ftrl_update(w, z, n, gi, alpha=0.1, beta=1.0, l1=1.0, l2=1.0):
    # gi: 当前样本在该特征上的梯度贡献
    if i not in z:
        z[i], n[i], w[i] = 0.0, 0.0, 0.0
    z[i] += gi
    n[i] += gi * gi
    sign = 1 if z[i] > 0 else -1 if z[i] < 0 else 0
    denom = l2 + (beta + n[i] ** 0.5) / alpha
    w[i] = -sign * max(abs(z[i]) - l1, 0.0) / denom
    return w[i]""",
                },
            },
            {
                "step": 5,
                "title": "与批量 LR、Deep 的选型",
                "body": "离线百万维 LR：可用 FTRL 或分布式 SGD+L1。在线 Wide：FTRL 仍是经典方案。深度模型一般用 Adam，不用 FTRL。\n\n理解 FTRL 有助于读懂推荐系统「线性记忆层 + 深度泛化层」双优化器部署模式。",
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "pnn": {
        "overview": "Product-based Neural Network（PNN）在 DNN 输入层加入 Product 层，用内积（IPNN）或外积（OPNN）显式建模 embedding 间二阶交互，再与线性项拼接送入 MLP 预测 CTR。",
        "architecture_diagram": """flowchart TB
  emb[各域 Embedding] --> linear[Linear 一阶]
  emb --> prod[Product 内积/外积]
  linear --> concat[拼接]
  prod --> concat
  concat --> mlp[MLP]
  mlp --> ctr[CTR]""",
        "chapters": [
            {
                "step": 1,
                "title": "拼接 embedding 的交叉瓶颈",
                "body": "早期 CTR 深度模型把各域 embedding 直接 concat 进 MLP。浅层 MLP 对交叉建模弱，需很深很宽才学到「域 A × 域 B」模式，Criteo 规模下难训且易过拟合。\n\nPNN 主张：在进 MLP 前用 Product 层显式生成二阶交互信号，减轻深层负担。",
            },
            {
                "step": 2,
                "title": "IPNN：内积积层",
                "body": "Inner Product NN 对所有域对 (i,j) 计算 g(e_i,e_j)=⟨e_i,e_j⟩，得到 C(m,2) 个标量，与原始 embedding 拼接后进 MLP。与 FM 二阶项思想相近，但 PNN 用 MLP 再加工交叉标量，表达更灵活。\n\n参数量：积层无额外权重（仅内积），主要参数在后续 MLP。",
                "latex": {
                    "title": "IPNN 内积",
                    "latex": r"g(\mathbf{e}_i,\mathbf{e}_j)=\langle\mathbf{e}_i,\mathbf{e}_j\rangle",
                    "explanation": "每对域一个标量交叉特征。",
                },
            },
            {
                "step": 3,
                "title": "OPNN：外积积层",
                "body": "Outer Product NN 计算 e_i⊗e_j（k×k 矩阵或展平），保留更多交叉维度信息，表达力强于 IPNN，但维度 O(m²k²) 膨胀，需线性压缩层。\n\n实践中 IPNN 更常用；OPNN 适合域数 m 较小场景。",
                "latex": {
                    "title": "OPNN 外积",
                    "latex": r"g(\mathbf{e}_i,\mathbf{e}_j)=\mathbf{e}_i\mathbf{e}_j^\top",
                    "explanation": "外积产生矩阵型交叉，需后续降维。",
                },
            },
            {
                "step": 4,
                "title": "与 FM、NFM 的关系",
                "body": "FM：O(kn) 闭式二阶，无 MLP。PNN：显式积层 + MLP 学高阶。NFM：用 bi-interaction pooling 把 FM 式交叉压成向量再 MLP——可看作 PNN 的改进折中。\n\nDeepFM 用 FM 支路 + DNN 并行；PNN 用 Product 层增强单路 DNN。",
            },
            {
                "step": 5,
                "title": "Criteo 实现要点",
                "body": "m=39 域时 IPNN 产生 741 个交叉标量，拼接 39×k embedding 后 MLP 输入维适中。k=10、MLP [512,256] 为常见配置。\n\n注意积层与 FM 二阶信息重叠，若同时用 FM 支路可能冗余；DeepFM 是更主流的并行架构。",
                "code": {
                    "title": "IPNN 域对內积",
                    "language": "python",
                    "file_ref": "ml/models/pnn.py",
                    "code": """import torch

def ipnn_products(embeddings):
    # embeddings: list of (B, k), length m
    products = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            products.append((embeddings[i] * embeddings[j]).sum(dim=1, keepdim=True))
    return torch.cat(products, dim=1)  # (B, m*(m-1)/2)""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "nfm": {
        "overview": "Neural Factorization Machines（NFM）将 FM 二阶交叉通过 Bi-Interaction Pooling 压缩为固定长度向量，与一阶项拼接后送入 MLP，在 FM 与 DeepFM 之间取得「交叉向量 + 深度」的平衡。",
        "architecture_diagram": """flowchart LR
  emb --> bi[Bi-Interaction Pooling]
  bi --> mlp[MLP]
  mlp --> ctr""",
        "chapters": [
            {
                "step": 1,
                "title": "FM 标量 vs 向量：Bi-Interaction 动机",
                "body": "FM 二阶项输出一个标量 interaction，信息压缩极致。若希望 MLP 在「交叉特征向量」上非线性变换，需要把 pairwise 交叉保留为向量而非立即求和。\n\nBi-Interaction Pooling：对 embedding 做 FM 式 pairwise 乘积再求和，得到 k 维向量 p，每个维度保留 latent 交叉信息。",
                "latex": {
                    "title": "Bi-Interaction",
                    "latex": r"\mathbf{p}=\sum_{i=1}^{n}\sum_{j=i+1}^{n}x_i x_j\,\mathbf{v}_i\odot\mathbf{v}_j",
                    "explanation": "⊙ 为逐元素乘；p∈R^k 再进 MLP。",
                },
            },
            {
                "step": 2,
                "title": "高效计算：与 FM 相同的 trick",
                "body": "p 可写成 0.5·[(Σ v_i x_i)² − Σ(v_i x_i)²] 的逐元素形式（向量版 FM trick），O(kn) 得到 k 维 p，无需 O(n²) 循环。\n\n得到 p 后与一阶线性项、可选原始 embedding 拼接，作为 MLP 输入。",
            },
            {
                "step": 3,
                "title": "MLP 学高阶非线性",
                "body": "MLP 在 p 上学习三阶及以上非线性组合。相对 DeepFM 的 FM 标量支路，NFM 把二阶信息以向量形式交给 MLP，表达更灵活，但失去 FM 支路的「显式标量加性」。\n\n结构：y=σ(MLP([p; 一阶; 可选 concat(emb)]))，单路网络，部署比 DeepFM 简单。",
            },
            {
                "step": 4,
                "title": "与 DeepFM、PNN 对比",
                "body": "DeepFM：FM 标量 + DNN 并行。PNN：内积标量拼接 + MLP。NFM：交叉向量 + MLP 单路。\n\n数据中等、想要比 FM 深但不想维护双支路时，NFM 是合理选择；大规模 CTR 竞赛更常见 DeepFM。",
            },
            {
                "step": 5,
                "title": "Criteo 代码直觉",
                "body": "embedding k=64 时 p 为 64 维，拼接一阶后 MLP [128,64]。Dropout 0.5 防过拟合。注意 NFM 论文原实现可去掉一阶大权重域的冗余拼接以省参。",
                "code": {
                    "title": "Bi-Interaction Pooling",
                    "language": "python",
                    "file_ref": "ml/models/nfm.py",
                    "code": """import torch

def bi_interaction_pooling(stack):
    # stack: (B, n_field, k)
    sum_emb = stack.sum(dim=1)
    sum_sq = (stack ** 2).sum(dim=1)
    return 0.5 * (sum_emb ** 2 - sum_sq)  # (B, k)""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
    "autoint": {
        "overview": "AutoInt 将每个 field 的 embedding 视为 Transformer 序列中的一个 token，用 Multi-Head Self-Attention 自动学习特征域之间的交叉权重，无需手工指定交叉对，是注意力机制在 CTR 特征交叉上的代表工作。",
        "architecture_diagram": """flowchart TB
  fields[各域 Embedding] --> mha[Multi-Head Attention ×L]
  mha --> res[残差 + FFN]
  res --> pool[Pooling]
  pool --> ctr[CTR]""",
        "chapters": [
            {
                "step": 1,
                "title": "特征即序列：Field = Token",
                "body": "传统 FM 用固定公式交叉所有对；FFM 按 field 分向量。AutoInt 把 m 个 field 的 embedding e₁…e_m 排成序列，长度 m（Criteo m=39），送入 Transformer 编码器。\n\n每个 field 可 attend 到其他所有 field，注意力权重 α_ij 即「域 i 对域 j 的交叉强度」，由数据学习而非人工规则。",
            },
            {
                "step": 2,
                "title": "Multi-Head Self-Attention 交叉",
                "body": "对每层：Q=K=V=堆叠的 field embedding，Attention(Q,K,V)=softmax(QK^T/√d)V。多头并行学习多种交叉模式（类似多种 FM 子空间）。\n\n相对 FM 的二阶固定，Attention 可视为「软交叉」：权重随样本变化，同一 field 对不同上下文关注不同对手域。",
                "latex": {
                    "title": "Self-Attention",
                    "latex": r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V",
                    "explanation": "field 间两两计算注意力，实现数据驱动的特征交叉。",
                },
            },
            {
                "step": 3,
                "title": "残差、FFN 与高阶",
                "body": "每层 Attention 后接残差 + LayerNorm + 前馈 FFN，再残差。堆叠 L 层（2–4 常见）可建模高阶交互：第二层 attention 在已混合表示上再交叉，类似深层交叉网络。\n\n参数量与 m、k、L 成正比；m=39 时远小于 NLP 序列长度，推理可接受。",
            },
            {
                "step": 4,
                "title": "Pooling 与 CTR 输出",
                "body": "L 层后对 m 个 field 向量做 mean pooling 或 flatten + MLP，得 logit 过 sigmoid。也可保留 CLS token 式可学习向量聚合。\n\n训练：LogLoss；正则：Dropout on attention；embedding 与 FM 初始化技巧类似。",
            },
            {
                "step": 5,
                "title": "与 DCN、AutoInt+ 及工业选型",
                "body": "DCN：显式多项式交叉递推；AutoInt：注意力软交叉，更灵活但可解释性弱。后续 AutoInt+、InterHAt 等改进多头与低秩结构。\n\n工业界：精排候选数百时 AutoInt 可行；超大规模需蒸馏或 hybrid（FM 召回 + AutoInt 精排）。Criteo 上 AutoInt 可略优于 DeepFM，但训练成本更高。",
                "code": {
                    "title": "单层 Field Attention（示意）",
                    "language": "python",
                    "file_ref": "ml/models/autoint.py",
                    "code": """import torch
import torch.nn.functional as F

def field_attention(embeddings, W_q, W_k, W_v):
    # embeddings: (B, m, k)
    Q, K, V = embeddings @ W_q, embeddings @ W_k, embeddings @ W_v
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V) + embeddings  # 残差""",
                },
            },
        ],
        "formulas": [],
        "mermaid_flow": None,
    },
}
