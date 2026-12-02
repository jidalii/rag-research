#!/usr/bin/env bash
# Run a local-model (Ollama) experiment without freezing a laptop.
#
#   scripts/run_local_safe.sh CONFIG MAX_SECONDS [MIN_FREE_PCT] [extra ragbench.run args]
#   scripts/run_local_safe.sh configs/experiments/musique_qwen.yaml 6600
#
# - Ollama serves one model, one request at a time; the run gets low CPU priority.
# - Stops after MAX_SECONDS, or as soon as macOS reports less than MIN_FREE_PCT
#   (default 12) system-wide free memory.
# - On exit, unloads the model from memory (and stops Ollama if this script started it).
# Runs are resumable: rerun the same command to continue where it stopped.
set -u
CONFIG=$1; MAX_S=$2; MIN_FREE=${3:-12}; shift 2; [ $# -gt 0 ] && shift
cd "$(dirname "$0")/.."
mkdir -p logs
NAME=$(basename "$CONFIG" .yaml)
LOG=logs/$NAME.log
note() { echo "[safe-run $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

STARTED_OLLAMA=0
if ! curl -s localhost:11434/api/version >/dev/null; then
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=2m \
    nohup nice -n 10 ollama serve >> logs/ollama.log 2>&1 &
  STARTED_OLLAMA=1
  for _ in $(seq 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 1; done
fi

free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}'; }

cleanup() {
  [ -n "${PID:-}" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null
  for m in $(ollama ps 2>/dev/null | awk 'NR>1 {print $1}'); do ollama stop "$m" >/dev/null 2>&1; done
  [ "$STARTED_OLLAMA" = 1 ] && pkill -f "ollama serve"
  note "stopped; model unloaded. lowest free memory during run ${MINF:-?}%, now $(free_pct)%"
}
trap cleanup EXIT INT TERM

note "start $CONFIG (limit ${MAX_S}s, stop below ${MIN_FREE}% free memory; now $(free_pct)% free)"
nice -n 10 .venv/bin/python -u -m ragbench.run "$CONFIG" "$@" >> "$LOG" 2>&1 &
PID=$!
T0=$(date +%s); MINF=100
while kill -0 "$PID" 2>/dev/null; do
  sleep 10
  F=$(free_pct); E=$(( $(date +%s) - T0 ))
  [ -n "$F" ] && [ "$F" -lt "$MINF" ] && MINF=$F
  if [ -n "$F" ] && [ "$F" -lt "$MIN_FREE" ]; then note "free memory ${F}% < ${MIN_FREE}%: stopping"; break; fi
  if [ "$E" -ge "$MAX_S" ]; then note "time limit ${MAX_S}s reached: stopping"; break; fi
done
kill -0 "$PID" 2>/dev/null || { wait "$PID"; note "run finished (exit $?)"; PID=; }
