# 推荐算法教学实验室

React + FastAPI 推荐算法教学与实验平台。覆盖协同过滤、矩阵分解、特征交叉、深度 CTR、序列推荐、图推荐与工程落地专题。

## 快速开始

### 1. 准备数据

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install -r ml/requirements.txt

# 生成演示数据（内置 MovieLens 风格小样本）或下载 MovieLens 1M 后处理
python ml/scripts/prepare_demo_data.py
python ml/scripts/build_sqlite.py
python ml/scripts/analyze_dataset.py
python ml/scripts/precompute_artifacts.py
```

### 2. 启动后端

```bash
cd backend
uvicorn app.main:app --reload --port 8123
```

推荐算法 API 默认使用 `8123`，避免和其他本地 FastAPI/Vite 项目常用的 `8000` 冲突。前端代理也默认指向这个端口；如需改端口，可启动前端前设置 `RECLAB_API_TARGET=http://127.0.0.1:你的端口`。

### 3. 启动前端

```bash
cd frontend
npm install
npm run dev
```

浏览器访问 http://localhost:5173

## 项目结构

- `frontend/` - React 教学 UI
- `backend/` - FastAPI 服务
- `ml/` - 算法实现与离线脚本
- `content/` - 算法教学内容（JSON）
- `data/` - 原始与处理后数据
- `artifacts/` - 预计算指标与推荐样例
- `artifacts/runtime_cache/` - 本地运行时推荐结果缓存，避免同一算法/用户/TopK 重复计算

## 数据集

主线：**MovieLens 1M**（见 `content/datasets/movielens-1m.json`）

补充：Criteo、Amazon Reviews、Yelp、MIND、LastFM、KuaiRec（下载说明见各数据集页面）
