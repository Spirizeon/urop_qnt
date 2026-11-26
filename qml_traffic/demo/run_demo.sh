#!/usr/bin/env bash
# Launch the live Streamlit demo at http://localhost:8501
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  uv venv .venv
fi
if ! .venv/bin/python -c 'import streamlit' 2>/dev/null; then
  uv pip install --python .venv/bin/python -r requirements-demo.txt
fi

# Nix hosts need libstdc++ on LD_LIBRARY_PATH for NumPy wheels.
GCC_LIB=""
for candidate in $(find /nix/store -path '*/lib/libstdc++.so.6' 2>/dev/null | head -40); do
  if file -L "$candidate" | grep -q 'ELF 64-bit'; then
    GCC_LIB="$(dirname "$candidate")"
    break
  fi
done
if [ -n "$GCC_LIB" ]; then
  export LD_LIBRARY_PATH="$GCC_LIB:${LD_LIBRARY_PATH:-}"
fi

PORT="${PORT:-8501}"
echo "Starting demo at http://localhost:${PORT}"
exec .venv/bin/streamlit run demo/app.py \
  --server.headless true \
  --server.address 0.0.0.0 \
  --server.port "$PORT" \
  "$@"
