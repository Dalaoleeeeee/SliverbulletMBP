#!/usr/bin/env bash
set -euo pipefail

TARGET_PLIST="$HOME/Library/LaunchAgents/com.dalaolee.mcd-coupon-scan.plist"

if [[ -f "$TARGET_PLIST" ]]; then
  launchctl bootout "gui/$(id -u)" "$TARGET_PLIST" >/dev/null 2>&1 || true
  rm -f "$TARGET_PLIST"
  echo "已卸载：$TARGET_PLIST"
else
  echo "未找到：$TARGET_PLIST（可能已卸载）"
fi


