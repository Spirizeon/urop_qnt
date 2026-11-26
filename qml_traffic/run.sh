#!/usr/bin/env bash
# Reproduce the experiment.  The LD_LIBRARY_PATH line is only needed on the
# Nix-based host used for this project; it is harmless on other Linux systems.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  uv venv .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi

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

exec .venv/bin/python src/solution.py "$@"
