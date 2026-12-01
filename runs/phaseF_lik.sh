#!/bin/bash
set -u
cd /local/scratch/a/wxie/eic/baseline_tracking_performance_agent
PY=/opt/local/bin/python3
echo "[F] resolution clean $(date -u +%H:%M:%S)"
$PY -m trkperf resolution --file-list filelists/clean26071_local.txt \
  --dataset-tag clean26071 --min-q2-tier 1 --min-reco-hits 4 --min-reco-si-hits 3 \
  --chunk-files 80 --cache-dir cache/clean26071_files || { echo "[F] FAIL clean"; exit 1; }
echo "[F] resolution bkg $(date -u +%H:%M:%S)"
$PY -m trkperf resolution --file-list filelists/bkg26071_local.txt \
  --dataset-tag bkg26071 --min-q2-tier 1 --min-reco-hits 4 --min-reco-si-hits 3 \
  --max-file-failures 10 --cache-dir cache/bkg26071_files || { echo "[F] FAIL bkg"; exit 1; }
echo "[F] compare $(date -u +%H:%M:%S)"
$PY -m trkperf compare --metric resolution_26071 \
  --clean output/resolution_clean26071.json --bkg output/resolution_bkg26071.json || echo "[F] compare FAILED"
echo "[F] plots $(date -u +%H:%M:%S)"
for tag in clean26071 bkg26071; do
  jb="output/resolution_${tag}.json"
  $PY -m trkperf plot --json "$jb" >/dev/null
  for r in barrel "backward endcap" "forward endcap"; do
    $PY -m trkperf plot --json "$jb" --grouped --eta-region "$r" >/dev/null || echo "[F] plot skip $tag/$r"
  done
  $PY -m trkperf plot --json "$jb" --grouped --eta-region barrel --eta-window=-1.0,1.0 >/dev/null
done
$PY scripts/make_ratio_plots.py || echo "[F] ratio FAILED"
echo "[F] DONE $(date -u)"
