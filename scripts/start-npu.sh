#!/system/bin/sh
# Start llama-server on the Hexagon NPU (HTP v73).
# Works as root OR as a normal (unprivileged) Termux app user: everything lives
# inside the runtime directory that contains this script's parent folder.
set -e
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR" || exit 1

export LD_LIBRARY_PATH="$DIR/lib:/vendor/lib64"
export ADSP_LIBRARY_PATH="$DIR/lib"
# New upstream build (b12905+) fixed HMX FA accuracy on v73. Do NOT set
# GGML_HEXAGON_MM_SELECT: leaving it unset enables the HMX tensor cores.
# FA_SELECT=1 selects the corrected FA path; with -fa on this is both correct
# and much faster than the old HVX-only fallback (pp ~60 -> ~200+ t/s,
# decode ~32 -> ~40 t/s). No root needed: libcdsprpc.so is a public vendor lib
# and the unsigned cDSP PD is accessible from an untrusted_app.
export GGML_HEXAGON_FA_SELECT="${GGML_HEXAGON_FA_SELECT:-1}"
# Busy-polling the DSP queue removes the per-batch wait on decode, but it pins
# one Linux core at 100%. On 8-core Snapdragons the scheduler puts that spinner
# on cpu7 - the Cortex-X4 prime core. OFF by default: tensor math is still 100%
# on HTP0, and this costs only ~3 t/s decode. Override with =1 if you want it.
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-0}"
export GGML_HEXAGON_OPQUEUE="${GGML_HEXAGON_OPQUEUE:-32}"
export GGML_HEXAGON_POWER_MODE="${GGML_HEXAGON_POWER_MODE:-burst}"

SEL=$(cat "$DIR/models/selected" 2>/dev/null)
if [ -z "$SEL" ]; then
  MODEL="${MODEL:-$DIR/models/model.gguf}"
elif [ "${SEL#/}" != "$SEL" ] && [ -f "$SEL" ]; then
  # Absolute path: a model dropped into /sdcard/npu-models or elsewhere.
  MODEL="$SEL"
elif [ -f "$DIR/models/$SEL" ]; then
  MODEL="$DIR/models/$SEL"
else
  MODEL="${MODEL:-$DIR/models/model.gguf}"
fi
if [ ! -f "$MODEL" ]; then MODEL="$DIR/models/model.gguf"; fi
CTX="${CTX:-8192}"
PORT="${PORT:-8090}"

# Idempotent: don't try to bind 8090 twice if the engine is already up.
if command -v curl >/dev/null 2>&1 && \
   curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "llama-server already running on http://127.0.0.1:${PORT} — nothing to do"
  exit 0
fi

# Belt and braces: keep every llama.cpp thread (control, tokenizer, FastRPC)
# off the highest-capacity core, which is cpu7 / Cortex-X4 on this device.
# All tensor math is on HTP0, so this does not touch inference speed.
# Override with NPU_CPU_MASK="0-6" (or any taskset list) if you want your own.
NPU_CPU_MASK="${NPU_CPU_MASK:-}"
if [ -z "$NPU_CPU_MASK" ]; then
  best=-1
  prime=""
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    cap=$(cat "$c/cpu_capacity" 2>/dev/null || echo 0)
    n=${c##*/cpu}
    if [ "${cap:-0}" -gt "$best" ]; then best=${cap:-0}; prime=$n; fi
  done
  if [ -n "$prime" ]; then
    for c in /sys/devices/system/cpu/cpu[0-9]*; do
      n=${c##*/cpu}
      [ "$n" = "$prime" ] && continue
      NPU_CPU_MASK="${NPU_CPU_MASK:+$NPU_CPU_MASK,}$n"
    done
  fi
fi
TASKSET=/data/data/com.termux/files/usr/bin/taskset
[ -x "$TASKSET" ] || TASKSET=$(command -v taskset 2>/dev/null || true)
RUNNER=""
if [ -n "$NPU_CPU_MASK" ] && [ -n "$TASKSET" ]; then
  echo "CPU affinity: llama-server pinned to $NPU_CPU_MASK (prime core excluded)"
  RUNNER="$TASKSET -c $NPU_CPU_MASK"
fi

exec $RUNNER ./bin/llama-server \
  -m "$MODEL" \
  --device HTP0 -ngl 99 \
  -t 4 -fa on -c "$CTX" -b 256 -ub 256 -np 1 \
  --host 127.0.0.1 --port "$PORT" \
  --jinja --reasoning-format deepseek \
  --no-webui
