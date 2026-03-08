#!/usr/bin/env bash
set -e

python -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

python ingest.py
python cluster.py

echo ""
echo "Setup complete."
echo "Start the server with:"
echo "  source venv/bin/activate && uvicorn app:app --host 0.0.0.0 --port 8000"
