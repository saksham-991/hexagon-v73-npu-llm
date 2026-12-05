#!/system/bin/sh
# One-shot question to the NPU model. Works as root or as a normal Termux user.
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR" || exit 1
export LD_LIBRARY_PATH="$DIR/lib:/vendor/lib64"
export ADSP_LIBRARY_PATH="$DIR/lib"
# HMX is enabled by leaving GGML_HEXAGON_MM_SELECT unset (build b12905+).
# FA_SELECT=1 + -fa on is the corrected, fast attention path on v73.
export GGML_HEXAGON_FA_SELECT="${GGML_HEXAGON_FA_SELECT:-1}"
# Busy-polling pegs one core (cpu7 / Cortex-X4 prime on 8-core Snapdragons).
# Disabled by default; inference stays fully on HTP0 either way.
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-0}"
export GGML_HEXAGON_OPQUEUE="${GGML_HEXAGON_OPQUEUE:-32}"
export GGML_HEXAGON_POWER_MODE="${GGML_HEXAGON_POWER_MODE:-burst}"
MODEL="${MODEL:-$DIR/models/lfm3-1.7b-frontier-q8_0.gguf}"
# Same affinity guard as start-npu.sh: exclude the highest-capacity core.
NPU_CPU_MASK="${NPU_CPU_MASK:-}"
if [ -z "$NPU_CPU_MASK" ]; then
  low=-1; little=""
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    cap=$(cat "$c/cpu_capacity" 2>/dev/null || echo 0); n=${c##*/cpu}
    if [ "$low" -lt 0 ] || [ "${cap:-0}" -lt "$low" ]; then low=${cap:-0}; little=$n; fi
  done
  [ -n "$little" ] && NPU_CPU_MASK="$little"
fi
TASKSET=/data/data/com.termux/files/usr/bin/taskset
[ -x "$TASKSET" ] || TASKSET=$(command -v taskset 2>/dev/null || true)
RUNNER=""
[ -n "$NPU_CPU_MASK" ] && [ -n "$TASKSET" ] && RUNNER="$TASKSET -c $NPU_CPU_MASK"
exec $RUNNER ./bin/llama-cli -m "$MODEL" --device HTP0 -ngl 99 -t 4 -fa on -c 4096 -st -p "$1" -n "${2:-256}"
