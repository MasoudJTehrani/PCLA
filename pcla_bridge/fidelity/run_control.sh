#!/usr/bin/env bash
# GPU-noise control run: record + replay with cuDNN autotuning off (--deterministic).
# Expectation: agents that set cudnn.benchmark=True (TFv5/TFv6) become bit-identical
# live↔bridge on the exact live plan; any residual on the GPS plan is the route origin.
#
# Usage:  bash run_control.sh [agent ...]   (default: tfv5_alltowns)
# Env:    DATA=~/pcla_fidelity_data_control  RUNS=2  HOST=10.21.13.26
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-$HOME/pcla_fidelity_data_control}"
RUNS="${RUNS:-2}"
HOST="${HOST:-10.21.13.26}"
PY="$HOME/miniconda3/envs/PCLA/bin/python"
export PYTHONNOUSERSITE=1 PCLA_WATCHDOG_SEC=1200 WANDB_MODE=disabled
AGENTS=("$@")
[ ${#AGENTS[@]} -eq 0 ] && AGENTS=(tfv5_alltowns)
mkdir -p "$DATA"
LOG="$DATA/control.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quiet() { grep -v -i "warn\|deprecat" | tail -4; }
ok() { [ -f "$1" ] && grep -q '"error": null' "$1"; }

for A in "${AGENTS[@]}"; do
    log "=== $A (deterministic) ==="
    for i in $(seq -f "%02g" 0 $((RUNS - 1))); do
        R="$DATA/$A/live_$i"
        if ! ok "$R/meta.json"; then
            rm -rf "$R"
            log "  live_$i: recording"
            (cd "$HERE" && timeout 7200 "$PY" record_live.py --agent "$A" --out "$R" --host "$HOST" --deterministic 2>&1 | quiet | tee -a "$LOG")
            ok "$R/meta.json" || { log "  live_$i FAILED"; continue; }
        fi
        for spec in gps:replay_gps_00 gps:replay_gps_01 exact:replay_exact_00 georef:replay_georef_00; do
            mode="${spec%%:*}"; out="$R/${spec#*:}"
            ok "$out/summary.json" && continue
            log "  replay live_$i/${spec#*:}"
            (cd "$HERE" && "$PY" replay_bridge.py --agent "$A" --rec "$R" --out "$out" --route "$mode" --deterministic 2>&1 | quiet | tee -a "$LOG")
        done
    done
done
(cd "$HERE" && "$PY" compare.py "$DATA" 2>&1 | tee -a "$LOG")
log "control finished"
