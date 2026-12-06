#!/bin/bash
# Start a four-process pipeline on this machine: stages 3..1 on ports 7873..7871 and the coordinator on 8090.
#   tools/research/local4.sh /models/stages/qwen3-0.6b-4 [NAME=VALUE ...]
# Stage directories come from `python3 -m pipeline.split`. Extra NAME=VALUE pairs are exported to every
# process, e.g. STAGE_DRAFT_REPO=Qwen/Qwen3-0.6B STAGE_DRAFT_REVISION=... STAGE_QUANT=int8w.
# Keys: STAGE_KEY and CPU_MESH_API_KEY from the environment, or random per run. Logs: $RUN_DIR (default /tmp/cpu-shard-run).
# CPUSET_STAGE pins every process to one CPU list (default: stage i on CPU i). Stop with: pkill -f "m pipeline[.]serve"
set -eu
D=$1; shift
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
RUN_DIR=${RUN_DIR:-/tmp/cpu-shard-run}; mkdir -p "$RUN_DIR"
pkill -f "m pipeline[.]serve" || true; sleep 1
export STAGE_KEY=${STAGE_KEY:-$(openssl rand -hex 32)} CPU_MESH_API_KEY=${CPU_MESH_API_KEY:-$(openssl rand -hex 24)}
export PYTHONPATH=$ROOT
for kv in "$@"; do export "$kv"; done
cd "$ROOT"
for i in 3 2 1 0; do
  next=""; [ $i -lt 3 ] && next="http://127.0.0.1:$((7870 + i + 1))"
  role=stage; port=$((7870 + i)); [ $i -eq 0 ] && role=coordinator && port=8090
  STAGE_DIR=$D/stage-$i STAGE_NEXT_URL=$next nohup taskset -c "${CPUSET_STAGE:-$i}" \
    python3 -m pipeline.serve $role --port $port > "$RUN_DIR/stage-$i.log" 2>&1 &
done
for _ in $(seq 1 180); do
  if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8090/health | grep -q 200; then
    echo "ready: http://127.0.0.1:8090 (CPU_MESH_API_KEY=$CPU_MESH_API_KEY)"; exit 0
  fi
  sleep 1
done
echo "not ready; see $RUN_DIR"; tail -n 5 "$RUN_DIR"/stage-*.log; exit 1
