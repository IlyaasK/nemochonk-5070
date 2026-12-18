#!/usr/bin/env bash
# run-omarchy-gates.sh
#
# Safe standalone runner for the official Omarchy Local AI lab gates (`lab.py try --on endpoint`).
# It starts `nemochonk serve --ctx 131072 ...` on a private loopback port, watches VRAM/RAM every
# 0.5 s, waits for /v1/models, runs all six gates (load, chat, reasoning, tools, context, speed),
# records peaks/headroom and the full gate output, then gracefully drains and stops the server
# from an EXIT trap.
#
# Safety floors (never lower):
#   - free VRAM  >= 1024 MiB (1 GiB)
#   - MemAvailable >= 4096 MiB (4 GiB)
# A breach sends SIGTERM to the nemochonk process this script started (then SIGKILL after 2 s).
# It never kills unrelated processes and never writes to the external local-ai-registry checkout:
# a private shadow registry is built under OUT_DIR with a copy of lab.py and the candidate launch.
#
# Usage:
#   scripts/run-omarchy-gates.sh
#
# Optional environment overrides (defaults are the RTX 5070 12GB + 32GB host configuration):
#   REGISTRY=$HOME/workspace/github.com/sybil-solutions/local-ai-registry
#   MODEL_DIR=$HOME/models/nemochonk-nano-siphon-5090-8d90b7b0
#   NEMOCHONK_BIN=$REPO_ROOT/target/release/nemochonk
#   PORT=8080 HOST=127.0.0.1 CTX=131072 RAM_GB=7.5 SERVE_FLAGS="--mtp"
#   OUT_DIR=$REPO_ROOT/scripts/omarchy-runs/<utc timestamp>
#   MIN_VRAM_FREE_MIB=1024 MIN_MEM_AVAILABLE_MIB=4096
#   READY_TIMEOUT_S=300 GATES_TIMEOUT_S=5400 DRAIN_TIMEOUT_S=25 WATCHDOG_INTERVAL_S=0.5
#   GPU_INDEX=0 GPU_NAME="RTX 5070"
#   MODEL_ID=nemochonk-nano-siphon-5090 ENGINE_ID=nemochonk-nano-siphon-5090-128k ENGINE_KIND=nemochonk
#   CARD=rtx-5070-12gb
#   WEIGHTS=hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf
#   MODEL_REL=models/nemochonk-nano-siphon-5090-8d90b7b0 BIN_REL=target/release/nemochonk
#   PROFILE_REL=omarchy-hot_profile.bin
#   NEEDS_HOST_RAM_GB=10.0 NEEDS_DISK_GB=59.82 (update from this script's measured drop/disk before PR)
#   ALLOW_OTHER_GPU_PROCS=0
#
# Exit: 0 = all six gates passed and no safety-floor breach; nonzero otherwise (see OUT_DIR/summary.txt).

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"

REGISTRY="${REGISTRY:-$HOME/workspace/github.com/sybil-solutions/local-ai-registry}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/nemochonk-nano-siphon-5090-8d90b7b0}"
BIN="${NEMOCHONK_BIN:-$REPO_ROOT/target/release/nemochonk}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
ENDPOINT="${ENDPOINT:-http://127.0.0.1:${PORT}}"
CTX="${CTX:-131072}"
RAM_GB="${RAM_GB:-7.5}"
SERVE_FLAGS="${SERVE_FLAGS:---mtp}"
PROFILE_REL="${PROFILE_REL:-omarchy-hot_profile.bin}"
MODEL_REL="${MODEL_REL:-models/nemochonk-nano-siphon-5090-8d90b7b0}"
BIN_REL="${BIN_REL:-target/release/nemochonk}"

MODEL_ID="${MODEL_ID:-nemochonk-nano-siphon-5090}"
ENGINE_ID="${ENGINE_ID:-nemochonk-nano-siphon-5090-128k}"
ENGINE_KIND="${ENGINE_KIND:-nemochonk}"
CARD="${CARD:-rtx-5070-12gb}"
WEIGHTS="${WEIGHTS:-hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf}"

GPU_INDEX="${GPU_INDEX:-0}"
GPU_NAME="${GPU_NAME:-}"
MIN_VRAM_FREE_MIB="${MIN_VRAM_FREE_MIB:-1024}"
MIN_MEM_AVAILABLE_MIB="${MIN_MEM_AVAILABLE_MIB:-4096}"
WATCHDOG_INTERVAL_S="${WATCHDOG_INTERVAL_S:-0.5}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-300}"
GATES_TIMEOUT_S="${GATES_TIMEOUT_S:-5400}"
DRAIN_TIMEOUT_S="${DRAIN_TIMEOUT_S:-25}"
ALLOW_OTHER_GPU_PROCS="${ALLOW_OTHER_GPU_PROCS:-0}"

NEEDS_HOST_RAM_GB="${NEEDS_HOST_RAM_GB:-10.0}"
NEEDS_DISK_GB="${NEEDS_DISK_GB:-59.82}"
REPO_COMMIT="${REPO_COMMIT:-$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}"
LAUNCH_INSTALL="${LAUNCH_INSTALL:-git clone https://github.com/IlyaasK/nemochonk-5070 nemochonk-repo && git -C nemochonk-repo checkout ${REPO_COMMIT} && cargo build --release --manifest-path nemochonk-repo/Cargo.toml && mkdir -p target/release && ln -sf ../../nemochonk-repo/target/release/nemochonk target/release/nemochonk}"

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/scripts/omarchy-runs/$RUN_ID}"

SERVER_PID=""
WD_PID=""
CLEANED=0

die() {
    local code="$1"
    shift
    echo "[omarchy-gates] ERROR: $*" >&2
    exit "$code"
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die 64 "required command not found: $1"
}

mem_available_mib() {
    awk '/^MemAvailable:/{print int($2/1024); exit}' /proc/meminfo 2>/dev/null
}

gpu_used_free_mib() {
    nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null \
        | head -n 1 \
        | awk -F, 'NR==1 {gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}'
}

summarize_memory() {
    [ -n "${OUT_DIR:-}" ] && [ -n "${MEM_CSV:-}" ] && [ -s "$MEM_CSV" ] || return 0
    local killed_line="no"
    [ -f "${WATCHDOG_KILLED_FILE:-/nonexistent}" ] && killed_line="$(cat "$WATCHDOG_KILLED_FILE" 2>/dev/null || echo yes)"
    {
        echo "watchdog_killed=${killed_line}"
        awk -F, \
            -v floor_vram="$MIN_VRAM_FREE_MIB" \
            -v floor_mem="$MIN_MEM_AVAILABLE_MIB" \
            -v killed="$killed_line" '
            NR == 1 { a0 = $2 + 0 }
            {
                a = $2 + 0; u = $3 + 0; f = $4 + 0
                if (NR == 1 || a < amin) amin = a
                if (NR == 1 || u > umax) umax = u
                if (NR == 1 || f < fmin) fmin = f
                n++
            }
            END {
                drop = a0 - amin
                if (drop < 0) drop = 0
                printf "samples=%d\n", n
                printf "MemAvailable_MiB: before=%d min=%d drop=%d (%.2f GiB)\n", a0, amin, drop, drop / 1024.0
                printf "VRAM_MiB: peak_used=%d min_free=%d (free_headroom_above_floor=%d)\n", umax, fmin, fmin - floor_vram
                printf "mem_headroom_above_floor_mib=%d\n", amin - floor_mem
                printf "host_ram_gb_candidate=%.2f\n", drop / 1024.0
                unsafe = (killed != "no") || (fmin < floor_vram) || (amin < floor_mem)
                tight = (fmin < 900) || (amin < 6144)
                printf "floor_verdict=%s\n", unsafe ? "UNSAFE" : (tight ? "TIGHT" : "SAFE")
            }' "$MEM_CSV"
        echo "floors_mib: free_vram>=${MIN_VRAM_FREE_MIB} MemAvailable>=${MIN_MEM_AVAILABLE_MIB}"
    } | tee "$OUT_DIR/summary.txt"
}

find_server_pids() {
    pgrep -f "(^|/)nemochonk serve .*--port ${PORT}( |$)" 2>/dev/null || true
}

cleanup() {
    [ "${CLEANED:-0}" = 1 ] && return 0
    CLEANED=1
    set +u
    if [ -n "${WD_PID:-}" ] && kill -0 "$WD_PID" 2>/dev/null; then
        kill "$WD_PID" 2>/dev/null || true
        wait "$WD_PID" 2>/dev/null || true
    fi
    # Always resolve actual /proc pids by command pattern; the shell's `$!` can
    # be a virtualized job id in some sandboxes and miss the real server.
    local pids
    pids="$(find_server_pids)"
    local uniq
    uniq="$(printf '%s\n' $pids | sort -u | sed '/^$/d')"
    if [ -n "$uniq" ]; then
        echo "[omarchy-gates] draining nemochonk serve (pid(s) $(echo $uniq)) with SIGTERM..." >&2
        for p in $uniq; do
            kill -TERM "$p" 2>/dev/null || true
        done
        local ticks=0
        local max_ticks=$(( ${DRAIN_TIMEOUT_S:-25} * 10 ))
        while [ "$ticks" -lt "$max_ticks" ]; do
            local left=""
            for p in $uniq; do
                if kill -0 "$p" 2>/dev/null; then left="$left $p"; fi
            done
            [ -z "$left" ] && break
            sleep 0.1
            ticks=$((ticks + 1))
        done
        for p in $uniq; do
            if kill -0 "$p" 2>/dev/null; then
                echo "[omarchy-gates] drain timeout (${DRAIN_TIMEOUT_S:-25}s); SIGKILL pid $p" >&2
                kill -KILL "$p" 2>/dev/null || true
            fi
        done
        if [ -n "${SERVER_PID:-}" ]; then
            wait "$SERVER_PID" 2>/dev/null || true
        fi
        SERVER_PID=""
    fi
    summarize_memory || true
    return 0
}

# ---------------------------------------------------------------------------
# Preflight checks (no server launched yet)
# ---------------------------------------------------------------------------
require_cmd nvidia-smi
require_cmd curl
require_cmd python3
require_cmd awk
require_cmd timeout
require_cmd du

[[ "$WEIGHTS" =~ ^[^@]+@[0-9a-f]{40}$ ]] || die 64 "WEIGHTS must be <repo>@<40-hex revision>, got: $WEIGHTS"
[ -d "$REGISTRY/lab" ] && [ -f "$REGISTRY/lab/lab.py" ] || die 64 "local-ai-registry checkout not found: $REGISTRY (set REGISTRY=...)"
[ -f "$REGISTRY/registry/cards/nvidia/${CARD}.json" ] || die 64 "card record not found: $CARD under $REGISTRY"
[ -d "$MODEL_DIR" ] || die 64 "MODEL_DIR does not exist: $MODEL_DIR"
[ -f "$MODEL_DIR/tekken.json" ] || die 64 "MODEL_DIR is missing tekken.json: $MODEL_DIR"
[ -f "$MODEL_DIR/experts.nchk" ] || die 64 "MODEL_DIR is missing experts.nchk: run 'nemochonk pack $MODEL_DIR $MODEL_DIR/experts.nchk' first"
[ -x "$BIN" ] || die 127 "nemochonk binary not found/executable: $BIN (build with 'cargo build --release')"
[[ "$GPU_INDEX" =~ ^[0-9]+$ ]] || die 64 "GPU_INDEX must be an integer, got: $GPU_INDEX"

mkdir -p "$OUT_DIR" || die 73 "cannot create OUT_DIR: $OUT_DIR"
OUT_DIR="$(cd -- "$OUT_DIR" && pwd)"
MEM_CSV="$OUT_DIR/memory.csv"
WATCHDOG_LOG="$OUT_DIR/watchdog.log"
WATCHDOG_KILLED_FILE="$OUT_DIR/watchdog_killed"
SERVE_LOG="$OUT_DIR/serve.log"
GATES_LOG="$OUT_DIR/gates.log"
RUN_INFO="$OUT_DIR/run-info.txt"
SHADOW="$OUT_DIR/registry-shadow"
WORKDIR="$OUT_DIR/run-cwd"
SHADOW_LAUNCH="$SHADOW/registry/launches/${ENGINE_ID}.json"

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

gpu_info="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=name,memory.total,memory.used,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader 2>/dev/null | head -n 1)"
[ -n "$gpu_info" ] || die 65 "nvidia-smi could not query GPU index $GPU_INDEX"
if [ -z "$GPU_NAME" ]; then
    GPU_NAME="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | sed -E 's/^NVIDIA (GeForce )?//')"
fi
[ -n "$GPU_NAME" ] || GPU_NAME="GPU $GPU_INDEX"

read -r used0 free0 <<< "$(gpu_used_free_mib)"
avail0="$(mem_available_mib)"
[[ "${used0:-}" =~ ^[0-9]+$ && "${free0:-}" =~ ^[0-9]+$ ]] || die 65 "could not parse nvidia-smi free VRAM"
[[ "${avail0:-}" =~ ^[0-9]+$ ]] || die 65 "could not parse MemAvailable"

echo "[omarchy-gates] baseline: MemAvailable ${avail0} MiB, VRAM used/free ${used0}/${free0} MiB"
echo "[omarchy-gates] floors: free VRAM >= ${MIN_VRAM_FREE_MIB} MiB, MemAvailable >= ${MIN_MEM_AVAILABLE_MIB} MiB"

[ "$avail0" -ge "$MIN_MEM_AVAILABLE_MIB" ] || die 65 "refusing to start: MemAvailable ${avail0} MiB is below floor ${MIN_MEM_AVAILABLE_MIB} MiB"
[ "$free0" -ge "$MIN_VRAM_FREE_MIB" ] || die 65 "refusing to start: free VRAM ${free0} MiB is below floor ${MIN_VRAM_FREE_MIB} MiB"

# One server on the GPU at a time: never kill anything here, only refuse/warn.
if pgrep -x "$(basename -- "$BIN")" >/dev/null 2>&1; then
    die 66 "another $(basename -- "$BIN") process is already running (one server on the GPU at a time)"
fi
gpu_procs="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
other_srv="$(printf '%s\n' "$gpu_procs" | grep -Ei 'nemochonk|llama-server|vllm|sglang|tabby|siphon|strata' || true)"
if [ -n "$other_srv" ] && [ "$ALLOW_OTHER_GPU_PROCS" != 1 ]; then
    die 66 "another inference server process appears to be on the GPU (set ALLOW_OTHER_GPU_PROCS=1 only if you are sure): $other_srv"
fi
if [ -n "$gpu_procs" ]; then
    echo "[omarchy-gates] note: existing GPU compute apps (not stopped):"
    printf '%s\n' "$gpu_procs" | sed 's/^/  /'
fi

# ---------------------------------------------------------------------------
# Build private shadow registry overlay (external registry is read-only)
# ---------------------------------------------------------------------------
mkdir -p "$SHADOW/lab" "$SHADOW/registry/launches" "$SHADOW/registry/engines" \
         "$SHADOW/registry/recipes/nvidia/$CARD" "$SHADOW/registry/cards/nvidia" "$WORKDIR"
cp "$REGISTRY/lab/lab.py" "$SHADOW/lab/lab.py" || die 73 "failed to copy lab.py into shadow registry"
cp "$REGISTRY/registry/cards/nvidia/${CARD}.json" "$SHADOW/registry/cards/nvidia/${CARD}.json" || die 73 "failed to copy card record"

EXTRA_FLAGS=()
if [ -n "$SERVE_FLAGS" ]; then
    read -r -a EXTRA_FLAGS <<< "$SERVE_FLAGS"
fi
CMD=("$BIN_REL" "serve" "--ctx" "$CTX" "--model-dir" "$MODEL_REL" "--ram-gb" "$RAM_GB" "${EXTRA_FLAGS[@]}" "--host" "$HOST" "--port" "$PORT" "--profile-path" "$PROFILE_REL")

# Symlink the real binary/model into the private working directory so the canonical launch
# command (and therefore lab.py's host pin digest) is stable and machine-independent.
mkdir -p "$WORKDIR/$(dirname -- "$BIN_REL")" "$WORKDIR/$(dirname -- "$MODEL_REL")"
ln -sfn "$BIN" "$WORKDIR/$BIN_REL" || die 73 "failed to symlink binary into workdir"
ln -sfn "$MODEL_DIR" "$WORKDIR/$MODEL_REL" || die 73 "failed to symlink model dir into workdir"

python3 - "$SHADOW_LAUNCH" "$ENGINE_ID" "$ENGINE_KIND" "$PORT" "$CTX" "$WEIGHTS" "$MODEL_REL" \
    "$NEEDS_HOST_RAM_GB" "$NEEDS_DISK_GB" "$REPO_COMMIT" "$LAUNCH_INSTALL" "${CMD[@]}" <<'PY'
import json, sys
out, engine_id, engine_kind, port, ctx, weights, model_rel, host_ram, disk_gb, commit, install = sys.argv[1:12]
cmd = sys.argv[12:]
repo, _, revision = weights.partition("@")
launch = {
    "id": engine_id,
    "kind": "host",
    "engine": engine_kind,
    "about": "NemoChonk-Nano-95B-A7B-Siphon-5090 (text-only AbsVQ-4D/8D + INT8 dense base + MXFP4 W1 on blocks 13/14, embedded MTP) on one RTX 5070 12GB: 3-tier VRAM / pinned DDR5 / io_uring O_DIRECT NVMe expert store with a fixed VRAM slot indirection table, wave-streamed grouped prefill MoE, batched FP8 DSA indexer, split-MQA, embedded MTP, Rust Tekken/Mistral-5 server.",
    "command": cmd,
    "install": install,
    "env": {},
    "port": int(port),
    "ctx": int(ctx),
    "seqs": 1,
    "vision": False,
    "backend": "nvidia",
    "weights": [{
        "repo": repo,
        "revision": revision,
        "at": model_rel,
        "layout": "dir",
    }],
    "source": f"https://github.com/IlyaasK/nemochonk-5070/tree/{commit}",
    "setup": "One RTX 5070 12GB (sm_120a, PCIe 5.0 x16), 32GB system RAM, local NVMe SSD. Weights are the text-only Siphon-5090 checkpoint. After downloading weights, build the expert pack on the host: target/release/nemochonk pack models/nemochonk-nano-siphon-5090-8d90b7b0 models/nemochonk-nano-siphon-5090-8d90b7b0/experts.nchk (~26.55 GB, counted in needs.disk_gb). Safety floors: >=1 GiB free VRAM and >=4 GiB MemAvailable at all times.",
    "needs": {
        "host_ram_gb": float(host_ram),
        "disk_gb": float(disk_gb),
        "fast_storage": "nvme",
    },
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(launch, f, indent=2)
    f.write("\n")
PY
[ -s "$SHADOW_LAUNCH" ] || die 73 "failed to write shadow launch: $SHADOW_LAUNCH"

# Record run metadata before launching.
{
    echo "started_utc=$(date -u +%FT%TZ)"
    echo "repository_commit=$REPO_COMMIT"
    echo "binary=$BIN"
    echo "binary_sha256=$(sha256sum "$BIN" 2>/dev/null | awk '{print $1}')"
    echo "model_dir=$MODEL_DIR"
    echo "model_dir_disk_bytes=$(du -sb "$MODEL_DIR" 2>/dev/null | awk '{print $1}')"
    echo "endpoint=$ENDPOINT"
    echo "host=$HOST port=$PORT ctx=$CTX ram_gb=$RAM_GB serve_flags=$SERVE_FLAGS"
    echo "command=${CMD[*]}"
    echo "floors_mib: free_vram>=${MIN_VRAM_FREE_MIB} MemAvailable>=${MIN_MEM_AVAILABLE_MIB}"
    echo "gpu_info=$gpu_info"
    echo "baseline: MemAvailable=${avail0}MiB VRAM_used=${used0}MiB VRAM_free=${free0}MiB"
    echo "needs: host_ram_gb=$NEEDS_HOST_RAM_GB disk_gb=$NEEDS_DISK_GB"
    echo "shadow_launch=$SHADOW_LAUNCH"
} > "$RUN_INFO" 2>&1

# ---------------------------------------------------------------------------
# Launch nemochonk serve (cwd = private workdir) + background watchdog
# ---------------------------------------------------------------------------
printf '%s,%s,%s,%s\n' "$(date +%s.%N)" "$avail0" "$used0" "$free0" > "$MEM_CSV"
: > "$WATCHDOG_LOG"

echo "[omarchy-gates] starting: (cd $WORKDIR && ${CMD[*]})"
(
    cd "$WORKDIR" || exit 1
    exec "${CMD[@]}"
) > "$SERVE_LOG" 2>&1 &
SERVER_PID=$!
# Resolve the real listening server pid for watchdog and cleanup (in some
# sandboxes `$!` is a virtualized job id that does not map to /proc).
for _i in $(seq 1 50); do
    real_pid="$(find_server_pids | head -n 1 || true)"
    if [ -n "$real_pid" ]; then
        SERVER_PID="$real_pid"
        break
    fi
    sleep 0.1
done
echo "[omarchy-gates] server pid $SERVER_PID; log: $SERVE_LOG"

(
    set +e
    while true; do
        avail="$(awk '/^MemAvailable:/{print int($2/1024); exit}' /proc/meminfo 2>/dev/null)"
        gvals="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1)"
        used=""; free=""
        if [ -n "$gvals" ]; then
            used="$(printf '%s\n' "$gvals" | awk -F, '{gsub(/[[:space:]]/,"",$1); print $1}')"
            free="$(printf '%s\n' "$gvals" | awk -F, '{gsub(/[[:space:]]/,"",$2); print $2}')"
        fi
        if [[ "${avail:-}" =~ ^[0-9]+$ && "${used:-}" =~ ^[0-9]+$ && "${free:-}" =~ ^[0-9]+$ ]]; then
            printf '%s,%s,%s,%s\n' "$(date +%s.%N)" "$avail" "$used" "$free" >> "$MEM_CSV"
            if kill -0 "$SERVER_PID" 2>/dev/null; then
                if [ "$avail" -lt "$MIN_MEM_AVAILABLE_MIB" ] || [ "$free" -lt "$MIN_VRAM_FREE_MIB" ]; then
                    reason="MemAvailable=${avail}MiB (floor ${MIN_MEM_AVAILABLE_MIB}), VRAM_free=${free}MiB (floor ${MIN_VRAM_FREE_MIB})"
                    echo "watchdog: $reason; stopping server pid $SERVER_PID" >> "$WATCHDOG_LOG"
                    printf '%s\n' "$reason" > "$WATCHDOG_KILLED_FILE"
                    kill -TERM "$SERVER_PID" 2>/dev/null
                    sleep 2
                    kill -KILL "$SERVER_PID" 2>/dev/null
                    exit 0
                fi
            fi
        else
            echo "watchdog: bad sample avail='${avail:-}' used='${used:-}' free='${free:-}'" >> "$WATCHDOG_LOG"
        fi
        sleep "$WATCHDOG_INTERVAL_S"
    done
) &
WD_PID=$!

# ---------------------------------------------------------------------------
# Wait for /v1/models
# ---------------------------------------------------------------------------
ready=0
deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
while [ "$(date +%s)" -le "$deadline" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[omarchy-gates] server exited before becoming ready; see $SERVE_LOG" >&2
        break
    fi
    if [ -f "$WATCHDOG_KILLED_FILE" ]; then
        echo "[omarchy-gates] watchdog stopped server during startup: $(cat "$WATCHDOG_KILLED_FILE")" >&2
        break
    fi
    models_json="$(curl -fsS -m 3 "$ENDPOINT/v1/models" 2>/dev/null)" || models_json=""
    if [[ "$models_json" == *'"id"'* ]]; then
        ready=1
        break
    fi
    sleep 2
done

if [ "$ready" -ne 1 ]; then
    echo "[omarchy-gates] FAIL: /v1/models did not become ready within ${READY_TIMEOUT_S}s" >&2
    tail -n 40 "$SERVE_LOG" >&2 || true
    exit 1
fi
echo "[omarchy-gates] READY: $models_json"

# ---------------------------------------------------------------------------
# Run official Omarchy Local AI gates (all 6) through lab.py
# ---------------------------------------------------------------------------
GATE_CMD=(python3 "$SHADOW/lab/lab.py" try "$WEIGHTS"
    --model "$MODEL_ID" --engine "$ENGINE_ID" --card "$CARD"
    --on endpoint --endpoint "$ENDPOINT" --gpu "$GPU_NAME")

echo "[omarchy-gates] running: ${GATE_CMD[*]}"
timeout "$GATES_TIMEOUT_S" "${GATE_CMD[@]}" 2>&1 | tee "$GATES_LOG"
GATES_RC=${PIPESTATUS[0]}

FINAL_RC=0
if [ -f "$WATCHDOG_KILLED_FILE" ]; then
    echo "[omarchy-gates] FAIL: safety watchdog stopped server: $(cat "$WATCHDOG_KILLED_FILE")" >&2
    FINAL_RC=1
elif [ "$GATES_RC" -ne 0 ]; then
    echo "[omarchy-gates] FAIL: lab.py try exited $GATES_RC (timeout=124); full log: $GATES_LOG" >&2
    FINAL_RC=1
else
    echo "[omarchy-gates] PASS: lab.py try reported all six gates passed"
fi

# Copy recipe/launch/evidence artifacts to stable paths in OUT_DIR.
cp "$SHADOW_LAUNCH" "$OUT_DIR/launch.json" 2>/dev/null || true
RECIPE_SRC="$(find "$SHADOW/registry/recipes" -type f -name '*.json' 2>/dev/null | sort | tail -n 1 || true)"
if [ -n "$RECIPE_SRC" ]; then
    cp "$RECIPE_SRC" "$OUT_DIR/recipe.json" 2>/dev/null || true
    echo "[omarchy-gates] recipe: $OUT_DIR/recipe.json (source: $RECIPE_SRC)"
fi
EVID_SRC="$(find "$SHADOW/lab/runs" -type f -name '*.json' 2>/dev/null | sort | tail -n 1 || true)"
if [ -n "$EVID_SRC" ]; then
    cp "$EVID_SRC" "$OUT_DIR/gates-evidence.json" 2>/dev/null || true
    cp "$EVID_SRC" "$OUT_DIR/$(basename "$EVID_SRC")" 2>/dev/null || true
    echo "[omarchy-gates] evidence: $OUT_DIR/gates-evidence.json (registry-run-name: $(basename "$EVID_SRC"))"
fi
echo "[omarchy-gates] full gate log: $GATES_LOG"
echo "[omarchy-gates] serve log: $SERVE_LOG"
echo "[omarchy-gates] memory csv: $MEM_CSV"
echo "[omarchy-gates] summary: $OUT_DIR/summary.txt"
exit "$FINAL_RC"
