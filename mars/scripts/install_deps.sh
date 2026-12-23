#!/usr/bin/env bash
# flash-attn-3-mars 依赖安装（离线感知）。
# 用法: bash mars/scripts/install_deps.sh [wheelhouse_dir]
# 有本地 wheelhouse 时离线安装（--no-index --find-links），否则回退包索引。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"
WHEELHOUSE="${1:-${WHEELHOUSE:-$HERE/../wheelhouse}}"
PYTHON="${PYTHON:-python3}"
if [ -d "$WHEELHOUSE" ] && [ -n "$(ls -A "$WHEELHOUSE" 2>/dev/null)" ]; then
  echo "[install_deps] offline install from wheelhouse: $WHEELHOUSE"
  "$PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
  echo "[install_deps] no wheelhouse found; falling back to package index"
  "$PYTHON" -m pip install -r "$REQ"
fi
echo "[install_deps] done. HCFLASH (libhcFlashAttn.so) is an SDK component — installed with HTHPCC SDK, not via pip."
