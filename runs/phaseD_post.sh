#!/bin/bash
# Wait for the Phase D driver to exit, then run the production diff.
REPO=/local/scratch/a/wxie/eic/baseline_tracking_performance_agent
cd "$REPO" || exit 1
while pgrep -f 'bash scripts/run_reproduction_26071.sh' >/dev/null; do sleep 60; done
sleep 30
{
  echo "driver exit at $(date -u '+%H:%M:%S') UTC"
  grep -cE '^\[repro\].*attempt 6' runs/repro_phaseD.log | xargs echo "runs that exhausted retries:"
  grep -E 'FAILED|error:|Error' runs/repro_phaseD.log | tail -5
} > runs/phaseD_post.log 2>&1
PYTHONPATH=$REPO /opt/local/bin/python3 /tmp/claude-140730/-local-scratch-a-wxie-eic-baseline-tracking-performance-agent/6e2dc3e5-b335-b900-8f61-8670c646d619/diffs/compare_productions.py > runs/phaseD_diff.txt 2>&1
touch runs/phaseD_reported
