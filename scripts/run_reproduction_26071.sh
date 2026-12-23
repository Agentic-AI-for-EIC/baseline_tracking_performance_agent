#!/usr/bin/env bash
# Same-campaign (26.07.1) clean-vs-background reproduction from the local
# gautschi copies, streamed over an ssh-tunnelled xrootd daemon
# (root://localhost:1294//...). Sequential by design: the efficiency metric
# on the 300-file clean sample is the memory peak and must not overlap the
# others. Resumable: every metric run is skipped if its JSON already exists.
# Ends with an AUXILIARY stage that regenerates everything the metric/plot
# loop does not cover: the 15 acceptance eta-slice survey PNGs, the 13
# bkg/clean ratio PNGs (scripts/make_ratio_plots.py), and the manual_QA
# txt/QA-PNG refresh - so one REFRESH=1 sweep leaves nothing stale.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT_DIR=${OUT_DIR:-output}
PLOTS_DIR=${PLOTS_DIR:-output/plot_tracking}
EXTRA_METRIC_FLAGS=${EXTRA_METRIC_FLAGS:-}
SKIP_MANUAL_QA=${SKIP_MANUAL_QA:-0}
mkdir -p runs "$OUT_DIR" "$PLOTS_DIR"
export PYTHONUNBUFFERED=1

tunnel_alive() { (exec 3<>/dev/tcp/127.0.0.1/1294) 2>/dev/null; }
# NOTE (updated 2026-11): the xrootd daemon binds 127.0.0.1 on ONE gautschi
# login node while gautschi.rcac.purdue.edu round-robins - the tunnel MUST
# land on the node where the daemon actually listens, so the serving node is
# PROBED (login00-04) instead of pinned (daemon ran from login02, then
# login04). GAUTSCHI_HOST=<host> overrides the probe. Server binary: gluex
# 4.9.1 (verified 2026-11 on EL9 - binds :1294, reads serve fine; the old
# OSG 4.2.1 path under /cvmfs/oasis.../osg/modules/ is gone and gluex 5.0.3
# is EL7-only: libssl.so.10 error; 3.3.2 is a last-resort fallback).
readonly XROOTD_BIN=/cvmfs/oasis.opensciencegrid.org/gluex/xrootd/4.9.1/bin/xrootd
readonly XROOTD_LIB=/cvmfs/oasis.opensciencegrid.org/gluex/xrootd/4.9.1/lib64
readonly XROOTD_ROOT=/scratch/gautschi/wxie/eIC_data_small_set
detect_gautschi_host() {
  for n in login00 login01 login02 login03 login04; do
    if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=8 \
         "$n.gautschi.rcac.purdue.edu" \
         '(ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -qw 1294' \
         2>/dev/null; then echo "$n.gautschi.rcac.purdue.edu"; return 0; fi
  done
  echo "login00.gautschi.rcac.purdue.edu"   # fall back: start_daemon lands here next
}
GAUTSCHI_HOST=${GAUTSCHI_HOST:-$(detect_gautschi_host)}
readonly GAUTSCHI_HOST
# A listening port is NOT proof the data path works: a half-dead tunnel
# accepts the TCP connection but forwards nothing, and uproot then hangs
# until "Operation expired". Verify with a real read of the first file.
stack_alive() {
  tunnel_alive || return 1
  timeout 120 python3 -c "
import uproot
t = uproot.open('root://localhost:1294//${XROOTD_ROOT}/clean/' + '$(head -1 filelists/clean26071_local.txt | xargs basename)')['events']
assert t.num_entries > 0
" 2>/dev/null
}
restart_tunnel() {
  echo "[repro] (re)starting tunnel to $GAUTSCHI_HOST"
  pkill -f "ssh .* -L 1294:" 2>/dev/null
  sleep 2
  setsid nohup ssh -o BatchMode=yes -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=8 -o ExitOnForwardFailure=yes -N -L 1294:127.0.0.1:1294 \
    "$GAUTSCHI_HOST" >> runs/xrd_tunnel.log 2>&1 < /dev/null &
  sleep 8
}
restart_daemon() {
  # A stale daemon from a killed session can hold port 1294 while serving
  # nothing; clear it before starting a fresh one.
  echo "[repro] (re)starting remote xrootd daemon on $GAUTSCHI_HOST"
  timeout 60 ssh -o BatchMode=yes "$GAUTSCHI_HOST" \
    "pkill -f 'xrootd.*-p 1294'; sleep 3; mkdir -p ~/xrdlog; \
     export LD_LIBRARY_PATH=${XROOTD_LIB}:\$LD_LIBRARY_PATH; \
     setsid nohup ${XROOTD_BIN} -p 1294 -b 127.0.0.1 -l ~/xrdlog/xrootd.log \
       ${XROOTD_ROOT} < /dev/null > ~/xrdlog/xrd_start.out 2>&1 & sleep 12" \
    >> runs/xrd_tunnel.log 2>&1
}
ensure_stack() {
  # Tunnel first (cheap), daemon second (a fresh daemon needs seconds to
  # initialise), then one last tunnel check - the daemon restart can take
  # down a tunnel that was bound to the old instance's fate.
  if stack_alive; then return 0; fi
  echo "[repro] data path down - restarting tunnel"
  restart_tunnel
  if stack_alive; then return 0; fi
  echo "[repro] tunnel up but no data - restarting remote daemon"
  restart_daemon
  restart_tunnel
  stack_alive || { echo "[repro] FATAL: data path still down after tunnel+daemon restart"; return 1; }
}
ensure_tunnel() { ensure_stack; }

FAILED=()
run_metric () {  # $1 metric  $2 tag  $3 filelist  [extra args...]
  local metric=$1 tag=$2 list=$3; shift 3
  local out="${OUT_DIR}/${metric}_${tag}.json"
  case "$metric" in
    acceptance|efficiency)
      local region=${EXTRA_REGION:-central}
      [[ $region == central ]] || out="${OUT_DIR}/${metric}_${region}_${tag}.json" ;;
    *) out="${OUT_DIR}/${metric}_${tag}.json" ;;
  esac
  if [[ -f $out ]]; then
    # REFRESH=1 was handled ONCE at startup (purge_stale_outputs): by the
    # time any metric runs, nothing stale exists, so skip-if-present here is
    # the correct resume semantics - a killed sweep restarts at the first
    # MISSING metric, not from scratch.
    echo "[repro] skip $metric/$tag (exists)"; return 0
  fi
  # Stochastic in-flight drops (fsspec_xrootd segfaults, endpoint hiccups)
  # are retried; the per-file read cache makes every retry after the first
  # cheap, so many attempts converge where few would die.
  local attempt=1
  while (( attempt <= 10 )); do
    ensure_stack || { echo "[repro] RETRY $metric/$tag (stack down, attempt $attempt)"; (( attempt++ )); continue; }
    echo "[repro] $metric $tag $(date -u +%H:%M:%S) (attempt $attempt)"
    # The reco-side 4/3 floor (config.RECO_MIN_HITS=4 / RECO_MIN_SILICON_HITS=3)
    # is the shipped default for the reco-consuming metrics; repeated here
    # explicitly so the canonical recipe is legible. acceptance is truth-only
    # and its CLI no longer even accepts these flags.
    reco_flags=()
    case "$metric" in
      efficiency|resolution|fake-rate)
        reco_flags=(--min-reco-hits 4 --min-reco-si-hits 3) ;;
    esac
    local extra_mflags=()
    if [[ -n $EXTRA_METRIC_FLAGS ]]; then
      read -r -a extra_mflags <<< "$EXTRA_METRIC_FLAGS"
    fi
    if python3 -m trkperf "$metric" --file-list "$list" --dataset-tag "$tag" \
      --min-q2-tier 1 --out-dir "$OUT_DIR" --plots-dir "$PLOTS_DIR" \
      "${reco_flags[@]}" "${extra_mflags[@]}" "$@"; then
      return 0
    fi
    echo "[repro] attempt $attempt failed for $metric/$tag - retrying"
    (( attempt++ ))
  done
  echo "[repro] FAIL $metric/$tag (10 attempts exhausted)"
  FAILED+=("$metric/$tag")
  return 1
}

# Chunk sizing for the heavy clean runs: 300 files / 4 chunks of 75-80. The
# 300-file clean efficiency peaked near the box's RAM ceiling in one pass;
# quarters bound it to roughly a quarter of that. bkg runs (500 x 99-event
# files, far fewer events than the clean side) complete in one pass and stay
# unchunked. Tunable, not magic.
readonly CHUNK_FILES_CLEAN=80

# REFRESH=1 (methodology change): purge ALL stale 26071 outputs ONCE, here,
# before any run - not per metric. Then the sweep is cleanly resumable: if it
# dies mid-way, RELAUNCH WITH REFRESH=0 and every finished metric is skipped
# while the first missing one regenerates. (Re-launching with REFRESH=1 again
# would wipe the finished ones - so don't.)
purge_stale_outputs() {
  echo "[repro] REFRESH=1: purging stale 26071 tables + comparisons in $OUT_DIR"
  for base in acceptance acceptance_backward acceptance_forward \
              efficiency efficiency_backward efficiency_forward \
              resolution fake-rate; do
    for tag in clean26071 bkg26071; do
      rm -f "${OUT_DIR}/${base}_${tag}.json" "${OUT_DIR}/${base}_${tag}.md" \
            "${OUT_DIR}/${base}_${tag}.root"
    done
  done
  for name in acceptance acceptance-backward acceptance-forward \
              efficiency efficiency-backward efficiency-forward \
              resolution fake-rate; do
    rm -f "${OUT_DIR}/${name}_26071_comparison.json" \
          "${OUT_DIR}/${name}_26071_comparison.md"
  done
}
[[ ${REFRESH:-0} == 1 ]] && purge_stale_outputs

for pair in "clean26071 filelists/clean26071_local.txt 0" \
            "bkg26071 filelists/bkg26071_local.txt 10"; do
  set -- $pair; tag=$1; list=$2; mf=$3
  extra=(--max-file-failures "$mf")
  # Cache every tag: the 3 acceptance + 3 efficiency region runs re-read the
  # same truth/hit/reco branch-sets per file; the pickled cache turns the
  # 2nd..nth read of each (file, branch-set) into local disk I/O.
  extra+=(--cache-dir "cache/${tag}_files")
  # This driver is sequential by construction (one metric at a time), so
  # the heavy runs never overlap in memory - no wait_mem guards needed.
  for metric in acceptance efficiency; do
    for region in central backward forward; do
      # Chunk only the heavy clean side; the bkg side proved itself in one pass.
      chunk=()
      if [[ $tag == clean* && $metric == efficiency ]]; then
        chunk=(--chunk-files "$CHUNK_FILES_CLEAN")
      fi
      EXTRA_REGION=$region run_metric "$metric" "$tag" "$list" \
        --region "$region" "${extra[@]}" "${chunk[@]}" || true
    done
  done
  chunk=()
  [[ $tag == clean* ]] && chunk=(--chunk-files "$CHUNK_FILES_CLEAN")
  run_metric resolution "$tag" "$list" "${extra[@]}" "${chunk[@]}" || true
  run_metric fake-rate "$tag" "$list" "${extra[@]}" || true
done

# comparisons + per-region grouped plots
# central metrics live at output/<metric>_<tag>.json; region metrics at
# output/<metric>_<region>_<tag>.json (central keeps the legacy name).
json_for () {  # $1 metric  $2 region("" for central)  $3 tag
  if [[ -n $2 ]]; then echo "${OUT_DIR}/$1_$2_$3.json"; else echo "${OUT_DIR}/$1_$3.json"; fi
}
for spec in "acceptance none" "acceptance backward" "acceptance forward" \
            "efficiency none" "efficiency backward" "efficiency forward" \
            "resolution none" "fake-rate none"; do
  m=${spec%% *}; r=${spec#* }; [[ $r == none ]] && r=""
  name="${m}${r:+-$r}"
  clean_json="$(json_for "$m" "$r" clean26071)"
  bkg_json="$(json_for "$m" "$r" bkg26071)"
  if [[ ! -f $clean_json || ! -f $bkg_json ]]; then
    echo "[repro] compare $name skipped (missing side)"
    FAILED+=("compare-$name")
    continue
  fi
  python3 -m trkperf compare --metric "${name}_26071" \
    --clean "$clean_json" \
    --bkg "$bkg_json" \
    --out-dir "$OUT_DIR" \
    || { echo "[repro] compare $name failed"; FAILED+=("compare-$name"); }
done
for m in acceptance efficiency resolution fake-rate; do
  for tag in clean26071 bkg26071; do
    for r in barrel "backward endcap" "forward endcap"; do
      case "$r" in
        barrel) base=$(json_for "$m" "" "$tag") ;;
        "backward endcap") base=$(json_for "$m" backward "$tag") ;;
        "forward endcap") base=$(json_for "$m" forward "$tag") ;;
      esac
      # resolution/fake-rate have no region-rule files: slice the central
      # JSON (same convention as the 26.02/26.07 mixed study).
      [[ $m == resolution || $m == fake-rate ]] && base=$(json_for "$m" "" "$tag")
      [[ -f $base ]] && python3 -m trkperf plot --json "$base" --grouped --eta-region "$r" \
          --plots-dir "$PLOTS_DIR" \
        || { echo "[repro] plot skip $m/$tag/$r"; FAILED+=("plot-$m/$tag/$r"); }
    done
    # |eta| < 1.0 core view inside the barrel, alongside the standard plots.
    base=$(json_for "$m" "" "$tag")
    [[ -f $base ]] && python3 -m trkperf plot --json "$base" --grouped \
        --eta-region barrel --eta-window=-1.0,1.0 \
        --plots-dir "$PLOTS_DIR" \
      || { echo "[repro] plot skip $m/$tag/barrel-window"; FAILED+=("plot-$m/$tag/barrel-window"); }
  done
done

# ---- auxiliary figures produced by NOTHING above ----
# These 28 PNGs + 2 QA dumps are NOT part of the base/grouped/window plot
# loop; without this stage they silently keep the previous methodology after
# a regeneration sweep.

# 15 acceptance eta-slice survey plots (clean only - acceptance is
# background-free), one invocation per region-rule JSON.
for spec in none backward forward; do
  r=${spec}; [[ $r == none ]] && j=${OUT_DIR}/acceptance_clean26071.json \
                              || j=${OUT_DIR}/acceptance_${r}_clean26071.json
  if [[ -f $j ]]; then
    python3 -m trkperf plot --json "$j" --eta-slices \
        --plots-dir "$PLOTS_DIR" \
      || { echo "[repro] eta-slices failed for $j"; FAILED+=("eta-slices-$spec"); }
  else
    echo "[repro] eta-slices skip $j (missing)"; FAILED+=("eta-slices-$spec")
  fi
done

# 13 bkg/clean ratio plots (efficiency x2 flavours + resolution).
python3 scripts/make_ratio_plots.py --out-dir "$OUT_DIR" --plots-dir "$PLOTS_DIR" \
  || { echo "[repro] ratio plots incomplete"; FAILED+=("ratio-plots"); }

# manual_QA eyeball dumps (open ROOT directly -> need the data stack).
# Written to .tmp and moved into place ONLY on a clean run (up to 3
# attempts): a transient XRootD drop must neither truncate the tracked txt
# to a traceback nor leave a half-written file behind.
if [[ $SKIP_MANUAL_QA == 1 ]]; then
  echo "[repro] manual_QA refresh skipped (SKIP_MANUAL_QA=1)"
elif [[ $EXTRA_METRIC_FLAGS == *"--max-vtx-"* ]]; then
  echo "[repro] manual_QA refresh skipped (custom --max-vtx-* flags not mirrored by manual_QA)"
elif ensure_stack; then
  qa_flags=()
  [[ " $EXTRA_METRIC_FLAGS " == *" --prompt-primary "* ]] && qa_flags=(--prompt-primary)
  for pair in "clean filelists/clean26071_local.txt manual_check/qa" \
              "bkg filelists/bkg26071_local.txt manual_check/qa_bkg"; do
    set -- $pair; kind=$1; list=$2; qa_dir=$3
    f=$(head -1 "$list")
    if [[ $OUT_DIR == output ]]; then
      out="manual_check/manual_QA_${kind}.txt"
    else
      out="${OUT_DIR}/manual_QA_${kind}.txt"
      qa_dir="${PLOTS_DIR}/qa_${kind}"
    fi
    tmp="${out}.tmp"
    ok=0
    for attempt in 1 2 3; do
      if python3 manual_check/manual_QA.py "$f" "$qa_dir" 2 "${qa_flags[@]}" > "$tmp" 2>&1 \
         && grep -q 'QA-INTS fake' "$tmp"; then ok=1; break; fi
      echo "[repro] manual_QA $kind attempt $attempt failed - retrying"
      sleep 5
    done
    if [[ $ok == 1 ]]; then
      mv "$tmp" "$out"; echo "[repro] manual_QA $kind refreshed -> $out"
    else
      rm -f "$tmp"
      echo "[repro] manual_QA refresh failed for $kind (tracked file kept)"
      FAILED+=("manual_QA-$kind")
    fi
  done
else
  echo "[repro] manual_QA refresh skipped (stack down)"
  FAILED+=("manual_QA-stack-down")
fi

if (( ${#FAILED[@]} )); then
  echo "[repro] DONE $(date -u) WITH FAILURES: ${FAILED[*]}"
  exit 1
fi
echo "[repro] DONE $(date -u)"
