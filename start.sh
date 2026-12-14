#!/bin/sh
# Grok Build가 넘기는 PORT에 붙인다. 로컬에서 직접 실행하면 8080.
set -eu
PORT="${PORT:-8080}"
exec python -m streamlit run streamlit_app.py \
  --server.address=0.0.0.0 \
  --server.port="$PORT" \
  --server.headless=true \
  --browser.gatherUsageStats=false
