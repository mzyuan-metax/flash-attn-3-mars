#!/usr/bin/env bash
# flash-attn-3-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh              # full gate (GPU1 + flock)
#   FA3_TEST_GPU=0 bash mars/tests/run_all.sh
#
# Steps (each under timeout; SUMLINE per step; exit 0 = all pass):
#   1 env      probe: torch/flash_attn/flash_attn_3 import + HCFLASH .so probe
#   2 e2e      forward e2e matrix vs fp32 reference (fa3_e2e.py, 32 cases)
#   3 bwd      backward matrix (fa3_backward.py, 32 cases)
#   4 parity   error-contract parity (fa3_error_parity.py)
#
# Backend: HCFLASH native line (SDK libhcFlashAttn.so via ctypes) — the
# installed flash_attn_3 must be the hcflash generation (3.1.0 line).
# GPU discipline: CUDA_VISIBLE_DEVICES default 1; flock-serialized on
# $FA3_TEST_LOCK (default /home/test/.gpu-test.lock); ht-smi post-check.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# repo-root self-check (relative depth guard)
if [ ! -f "$REPO/setup.py" ] || [ ! -d "$REPO/flash_attn_3" ]; then
    echo "run_all.sh: repo-root self-check FAILED (looked in $REPO)" >&2
    exit 4
fi

# GPU lock (re-exec under flock)
LOCK="${FA3_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${FA3_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export FA3_TEST_LOCKED=1
    exec flock -w "${FA3_TEST_LOCK_TIMEOUT:-7200}" "$LOCK" bash "$0" "$@"
fi

# environment (HCFLASH runtime needs ompi + SDK libs; see mars/ENV.md)
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${FA3_TEST_GPU:-1}"
GPU="$CUDA_VISIBLE_DEVICES"
# test the repo tree's package (mars/tests is the reproducible entry; the
# installed wheel mirrors it — PYTHONPATH precedence exercises the tree)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
STEP_TIMEOUT="${FA3_STEP_TIMEOUT:-1800}"

PY="${FA3_PYTHON:-}"
if [ -z "$PY" ]; then
    for cand in "$HOME/venv-fa3-310/bin/python" "$HOME/fa-venv/bin/python" python3; do
        [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 && \
            "$cand" -c "import torch, flash_attn_3" >/dev/null 2>&1 && { PY="$cand"; break; }
    done
fi
[ -n "$PY" ] || { echo "FATAL: no python with torch+flash_attn_3 found" >&2; exit 4; }

REPORT="${FA3_REPORT:-/tmp/fa3-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0

echo "=== flash-attn-3-mars functional test runner ==="
echo "repo: $REPO | python: $PY | gpu: $GPU | report: $REPORT"

run_step() {  # run_step <name> <cmd...>
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "$STEP_TIMEOUT" "$@" 2>&1 | tee -a "$REPORT"
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc")
    [ "$rc" -ne 0 ] && RC_ALL=1
}

# step 1: env probe
echo; echo "===== env ====="
ht-smi 2>/dev/null | tail -6 || true
(cd /tmp && "$PY" - <<'EOF' 2>&1 | tee -a "$REPORT"
import torch, flash_attn, flash_attn_3
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| devices:", torch.cuda.device_count())
print("flash_attn:", flash_attn.__version__,
      "| flash_attn_3:", getattr(flash_attn_3, "__version__", "?"))
EOF
)

run_step e2e    "$PY" "$HERE/fa3_e2e.py"
run_step bwd    "$PY" "$HERE/fa3_backward.py"
run_step parity "$PY" "$HERE/fa3_error_parity.py"

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
echo; echo "== ht-smi (post-run; Process section must show no leftover) =="
ht-smi 2>/dev/null | tail -6 || true

if [ "$RC_ALL" -eq 0 ]; then
    echo "RESULT: ALL PASS"; exit 0
else
    echo "RESULT: FAILURES PRESENT"; exit 1
fi
