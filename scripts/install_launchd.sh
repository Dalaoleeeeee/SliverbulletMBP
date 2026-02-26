#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST_TEMPLATE="$ROOT_DIR/launchd/com.dalaolee.mcd-coupon-scan.plist"

if [[ ! -f "$PLIST_TEMPLATE" ]]; then
  echo "未找到 plist 模板：$PLIST_TEMPLATE" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "找不到 python3，请先安装 Python 3。" >&2
  exit 1
fi

LOG_DIR="$HOME/Library/Logs/mcd-coupon-bot"
mkdir -p "$LOG_DIR"

TARGET_PLIST="$HOME/Library/LaunchAgents/com.dalaolee.mcd-coupon-scan.plist"
mkdir -p "$(dirname "$TARGET_PLIST")"

sed \
  -e "s|__PYTHON__|$PYTHON_BIN|g" \
  -e "s|__WORKDIR__|$ROOT_DIR|g" \
  -e "s|__LOGDIR__|$LOG_DIR|g" \
  "$PLIST_TEMPLATE" > "$TARGET_PLIST"

launchctl bootout "gui/$(id -u)" "$TARGET_PLIST" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "$TARGET_PLIST"
launchctl enable "gui/$(id -u)/com.dalaolee.mcd-coupon-scan"
launchctl kickstart -k "gui/$(id -u)/com.dalaolee.mcd-coupon-scan" || true

echo "已安装并启动：$TARGET_PLIST"
echo "日志目录：$LOG_DIR"
echo "手动领取：cd \"$ROOT_DIR\" && $PYTHON_BIN -m mcd_coupon_bot claim"


