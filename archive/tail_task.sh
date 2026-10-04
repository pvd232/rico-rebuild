#!/usr/bin/env bash
# Universal background task log monitor
# Finds and tails the most recent task log automatically

TASKS_DIR="/Users/machina/.gemini/antigravity-ide/brain/dfd7eada-dbe7-4704-8e55-c70b264f20e5/.system_generated/tasks"

LATEST_LOG=$(ls -t "${TASKS_DIR}"/task-*.log 2>/dev/null | head -n 1)

if [ -z "$LATEST_LOG" ]; then
    echo "No task logs found in $TASKS_DIR"
    exit 1
fi

echo "================================================================================"
echo "📡 TAILING LATEST AGENT TASK LOG: $(basename "$LATEST_LOG")"
echo "Path: $LATEST_LOG"
echo "================================================================================"
echo ""

tail -n 30 -f "$LATEST_LOG"
