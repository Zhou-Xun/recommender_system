#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -r backend/requirements.txt -r ml/requirements.txt pytest httpx

python ml/scripts/generate_content.py
python ml/scripts/prepare_demo_data.py
python ml/scripts/build_sqlite.py
python ml/scripts/analyze_dataset.py
python ml/scripts/precompute_artifacts.py

echo "Setup complete. Start backend: cd backend && uvicorn app.main:app --reload --port 8123"
echo "Start frontend: cd frontend && npm run dev"
