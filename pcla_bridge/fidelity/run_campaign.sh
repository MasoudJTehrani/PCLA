#!/usr/bin/env bash
# Fidelity campaign: for each agent, N live recordings on the CARLA server, each replayed
# through PCLA-Bridge (no server); live_00 is replayed 3x (repeatability) + once with the
# exact live plan (diagnostic). Resumable: finished steps are skipped on a re-run.
#
# Usage:  bash run_campaign.sh [agent ...]          (default: one variant per family)
# Env:    DATA=~/pcla_fidelity_data  RUNS=10  HOST=10.21.13.26
#         PRUNE=1  delete frames/ of live_01.. after their replay (keeps live_00 whole)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-$HOME/pcla_fidelity_data}"
RUNS="${RUNS:-10}"
HOST="${HOST:-10.21.13.26}"
PRUNE="${PRUNE:-0}"
PY="$HOME/miniconda3/envs/PCLA/bin/python"
export PYTHONNOUSERSITE=1                 # ~/.local antlr4 breaks some agents
export PCLA_WATCHDOG_SEC=1200             # VLAs can take minutes to load cold
export WANDB_MODE=disabled                # wor/lbc call wandb.init and upload a video per run otherwise
AGENTS=("$@")
[ ${#AGENTS[@]} -eq 0 ] && AGENTS=(neat_aim2dsem lbc_lb wor_lb lav_lav if_if tt_tt tfv3_tf tfv4_l6_0
                                    tfv5_alltowns tfv6_regnet simlingo_simlingo lmdrive_llava
                                    minddrive_05b orion_base)
mkdir -p "$DATA"
LOG="$DATA/campaign.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quiet() { grep -v -i "warn\|deprecat" | tail -4; }

done_live()   { [ -f "$1/meta.json" ] && grep -q '"error": null' "$1/meta.json"; }
done_replay() { [ -f "$1/summary.json" ] && grep -q '"error": null' "$1/summary.json"; }

replay() {  # agent rec out mode
    if done_replay "$3"; then return; fi
    log "  replay $(basename "$2")/$(basename "$3")"
    (cd "$HERE" && "$PY" replay_bridge.py --agent "$1" --rec "$2" --out "$3" --route "$4" 2>&1 | quiet | tee -a "$LOG")
}

for A in "${AGENTS[@]}"; do
    log "=== $A ==="
    for i in $(seq -f "%02g" 0 $((RUNS - 1))); do
        R="$DATA/$A/live_$i"
        if ! done_live "$R"; then
            rm -rf "$R"
            log "  live_$i: recording"
            (cd "$HERE" && timeout 7200 "$PY" record_live.py --agent "$A" --out "$R" --host "$HOST" 2>&1 | quiet | tee -a "$LOG")
            done_live "$R" || { log "  live_$i FAILED (see above); continuing"; continue; }
        fi
        replay "$A" "$R" "$R/replay_gps_00" gps
        if [ "$i" = "00" ]; then
            replay "$A" "$R" "$R/replay_gps_01" gps
            replay "$A" "$R" "$R/replay_gps_02" gps
            replay "$A" "$R" "$R/replay_exact_00" exact
        elif [ "$PRUNE" = "1" ] && done_replay "$R/replay_gps_00"; then
            rm -rf "$R/frames"
        fi
    done
    (cd "$HERE" && "$PY" compare.py "$DATA" --agents "$A" 2>&1 | tail -3 | tee -a "$LOG")
done
(cd "$HERE" && "$PY" compare.py "$DATA" 2>&1 | tee -a "$LOG")
log "campaign finished"
