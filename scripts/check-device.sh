#!/system/bin/sh
# Quick compatibility check. Runs as a normal user — no root needed.
# Tells you whether this Snapdragon device can run the Hexagon NPU LLM.
echo "=== Hexagon NPU compatibility check ==="
SOC=$(getprop ro.soc.model 2>/dev/null)
BOARD=$(getprop ro.board.platform 2>/dev/null)
MODEL=$(getprop ro.product.model 2>/dev/null)
echo "model:  $MODEL"
echo "soc:    $SOC ($BOARD)"
echo "android: $(getprop ro.build.version.release 2>/dev/null)"

ok=1
warn() { echo "  [WARN]  $*"; }
good() { echo "  [OK]    $*"; }

# 1. FastRPC must be a public library so an unprivileged app can dlopen it.
if grep -q "libcdsprpc.so" /vendor/etc/public.libraries.txt /system/etc/public.libraries.txt 2>/dev/null; then
  good "libcdsprpc.so is public (non-root NPU access possible)"
else
  warn "libcdsprpc.so is not in public.libraries.txt — non-root may fail"
  ok=0
fi

# 2. An unsigned PD shell must exist on the DSP.
SHELLS=$(ls /vendor/dsp/*/fastrpc_shell_unsigned_* /vendor/lib/rfsa/adsp/fastrpc_shell_unsigned_* 2>/dev/null | head -3)
if [ -n "$SHELLS" ]; then
  good "unsigned PD shell found: $(echo "$SHELLS" | tr '\n' ' ')"
elif ! ls /vendor/dsp >/dev/null 2>&1; then
  echo "  [INFO]  /vendor/dsp is SELinux-restricted from an app — shell check skipped"
  echo "         (the installer's FastRPC self-test is the real proof)"
else
  warn "no fastrpc_shell_unsigned_* found — custom skels may be rejected"
  ok=0
fi

# 3. Enough free RAM for a ~1 GB Q4_0 model plus KV/cache.
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
if [ -n "$avail" ] && [ "$avail" -ge 1800 ]; then
  good "MemAvailable ~${avail} MB"
else
  warn "MemAvailable ~${avail:-?} MB — a 1.7B Q4_0 model needs ~1.5-2 GB"
  ok=0
fi

# 4. The runtime ships HTP skels for v73, v75, v79, v81 and v85.
echo "  [INFO]  bundled HTP kernels: v73 / v75 / v79 / v81 / v85"
case "$SOC" in
  SM7675|SM8550|SM8560|SM8635|SM8750*) good "SoC is in the tested/modern Snapdragon family" ;;
  *) echo "  [INFO]  SoC not in the tested list; v73+ Hexagon should still work" ;;
esac

if [ "$ok" -eq 1 ]; then
  echo "RESULT: likely compatible — run 'bash scripts/install-noroot.sh'."
else
  echo "RESULT: some checks failed; NPU inference may not work on this device."
fi
