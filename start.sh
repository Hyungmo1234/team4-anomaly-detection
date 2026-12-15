#!/bin/sh
# 로컬에서 포트를 바꿔 띄울 때. Community Cloud는 이 파일을 쓰지 않고 app.py를 실행한다.
set -eu
if [ -n "${PORT:-}" ]; then
  exec python -m streamlit run app.py \
    --server.port="$PORT" \
    --server.headless=true \
    --browser.gatherUsageStats=false
fi
exec python -m streamlit run app.py --browser.gatherUsageStats=false
