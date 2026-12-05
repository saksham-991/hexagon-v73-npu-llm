#!/data/data/com.termux/files/usr/bin/bash
# Install the invisible freeform keepalive APK and a boot hook.
# Requires the root manager's /data/adb/service.d support (crDroid/Magisk/KernelSU).
set -eu

APK="${1:-$HOME/Downloads/desktop-keeper-debug.apk}"
HOOK=/data/adb/service.d/99-desktop-keeper.sh
TMP=$(mktemp)

[ -f "$APK" ] || { echo "APK not found: $APK" >&2; exit 1; }
sudo /system/bin/pm install -r "$APK"

cat > "$TMP" <<'EOF'
#!/system/bin/sh
# Wait for the launcher, then hold one invisible freeform task. No watchdog:
# the official Ctrl+Window+Up desktop exit shortcut stays authoritative.
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  /system/bin/dumpsys activity activities 2>/dev/null | grep -q "type=home" && break
  sleep 2
done
/system/bin/am start-activity --user 0 --windowingMode 5 \
  -n com.pad7.desktopkeeper/.KeeperActivity >/dev/null 2>&1
sleep 2
TID=$(/system/bin/dumpsys activity activities 2>/dev/null | awk '
  /\* Task\{/ && /com.pad7.desktopkeeper/ && /mode=freeform/ {
    if (match($0, /#[0-9]+/)) { print substr($0, RSTART+1, RLENGTH-1); exit }
  }')
SIZE=$(/system/bin/wm size 2>/dev/null | sed -n 's/.*: \([0-9]*\)x\([0-9]*\)/\1 \2/p')
set -- $SIZE
if [ -n "$TID" ] && [ -n "$1" ] && [ -n "$2" ]; then
  /system/bin/am task resize "$TID" $(($1 - 40)) $(($2 - 40)) "$1" "$2" >/dev/null 2>&1
fi
exit 0
EOF

sudo cp "$TMP" "$HOOK"
sudo /system/bin/chmod 0755 "$HOOK"
rm -f "$TMP"
echo "installed desktop keeper + boot hook at $HOOK"
echo "reboot, or run: sudo /system/bin/am start-activity --windowingMode 5 -n com.pad7.desktopkeeper/.KeeperActivity"
