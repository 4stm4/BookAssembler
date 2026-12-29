#!/bin/bash
# The image's two servers: the API (uvicorn, :8000) and the gateway that
# serves the UI and passes /api/v1 on to it (node, :3000).
#
# When either one stops, the other is stopped too and the container exits
# with that status, for its restart policy to bring both back up. Started as
# `sh -c "uvicorn ... & node ..."`, a backend that died - killed for memory
# on a big PDF - left the gateway running: the container stayed up, every
# /api/v1 call answered 504, and nothing restarted it.
set -u

stopping=0
api_pid=""
web_pid=""

shutdown_children() {
    stopping=1
    for pid in "$api_pid" "$web_pid"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
}

# docker stop sends SIGTERM to PID 1, which is this script: pass it on.
trap shutdown_children TERM INT

python3 -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 &
api_pid=$!
if [ "$stopping" -ne 0 ]; then
    shutdown_children
    wait "$api_pid" 2>/dev/null || true
    exit 143
fi

node dist/server.cjs &
web_pid=$!
if [ "$stopping" -ne 0 ]; then
    shutdown_children
    wait "$api_pid" "$web_pid" 2>/dev/null || true
    exit 143
fi

wait -n "$api_pid" "$web_pid"
status=$?
shutdown_children
wait "$api_pid" "$web_pid" 2>/dev/null || true
exit "$status"
