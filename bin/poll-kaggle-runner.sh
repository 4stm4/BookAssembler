#!/usr/bin/env bash
# poll-kaggle-runner.sh — опрашивает статус kernel'а до тех пор, пока
# он не перейдёт в RUNNING (или complete/error). Возвращает 0 при
# успехе, 1 при ошибке, 2 при timeout.
#
# Использование:
#   bin/poll-kaggle-runner.sh                       # ждать до 15 мин
#   TIMEOUT_SEC=600 bin/poll-kaggle-runner.sh       # ждать 10 мин
#   INTERVAL=15 bin/poll-kaggle-runner.sh           # опрос каждые 15 с

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KERNEL_ID="$(KAE_KERNEL_META="$REPO_ROOT/colab/kaggle-runner/kernel-metadata.json" python3 - <<'PY'
import json, os
with open(os.environ["KAE_KERNEL_META"], encoding="utf-8") as fh:
    print(json.load(fh)["id"])
PY
)"
TIMEOUT_SEC="${TIMEOUT_SEC:-900}"
INTERVAL="${INTERVAL:-20}"

if [ -n "${KAE_KAGGLE_CLI:-}" ]; then
  KAG="$KAE_KAGGLE_CLI"
else
  KAG="$REPO_ROOT/.scratchpad/kag-venv/bin/kaggle"
fi

err_file="$(mktemp)"
trap 'rm -f "$err_file"' EXIT

DEADLINE=$(( $(date +%s) + TIMEOUT_SEC ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  status_err=""
  : > "$err_file"
  if status_line="$("$KAG" kernels status "$KERNEL_ID" 2>"$err_file")"; then
    echo "$(date -u +%H:%M:%S) $status_line"
    if printf '%s\n' "$status_line" | grep -Eqi '(has status "|status:[[:space:]]*"?)(KernelWorkerStatus\.)?(RUNNING|COMPLETE)("|$|[[:space:]])'; then
      if ! printf '%s\n' "$status_line" | grep -Eqi '\b(INCOMPLETE|NOT RUNNING|NOT COMPLETE)\b'; then
        exit 0
      fi
    elif printf '%s\n' "$status_line" | grep -Eqi '(has status "|status:[[:space:]]*"?)(KernelWorkerStatus\.)?(ERROR|CANCEL)'; then
      exit 1
    fi
  else
    status_err="$(cat "$err_file" 2>/dev/null || true)"
    echo "$(date -u +%H:%M:%S) poll retry: ${status_err:-command failed}"
  fi
  sleep "$INTERVAL"
done
echo "timeout waiting for $KERNEL_ID"
exit 2
