#!/bin/bash
# pyspy_watch.sh - [V104] TP0 hang watchdog for control launches on 96.
# Every 45s: find the latest Worker_TP0 pid mentioned in the control log and
# py-spy dump it. If a rank-0 hang recurs (like #17's 300s FileStore rendezvous
# timeout), the last dump shows the exact stuck stack.
# Usage: docker exec -d glm-5.3-train bash /data/v104/pyspy_watch.sh
LOG=${1:-/data/v104/control3_glmoe_spec_96.log}
OUTLOG=/data/v104/pyspy_tp0.log
: > "$OUTLOG"
for i in $(seq 1 40); do
    P=$(grep -oE "Worker_TP0_EP0 pid=[0-9]+" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    if [ -n "$P" ]; then
        echo "=== cycle $i pid $P $(date -u '+%F %T') ===" >> "$OUTLOG"
        py-spy dump --pid "$P" >> "$OUTLOG" 2>&1
    fi
    sleep 45
done
echo "=== watcher done $(date -u '+%F %T') ===" >> "$OUTLOG"
