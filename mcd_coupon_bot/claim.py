from __future__ import annotations

import argparse

from mcd_coupon_bot.mcp_client import McpClient
from mcd_coupon_bot.scan import scan_available_coupons
from mcd_coupon_bot.state import ScanState


def main() -> int:
    ap = argparse.ArgumentParser(description="手动确认后领取麦当劳麦麦省可领取优惠券")
    ap.add_argument("--dry-run", action="store_true", help="只展示将要领取的券，不实际领取")
    args = ap.parse_args()

    state = ScanState.load()
    if state.last_scan_summary:
        print(f"[last scan] {state.last_scan_summary}")

    summary, _raw, _items, claimable = scan_available_coupons()
    print(f"[now] {summary}")

    if not claimable:
        print("当前没有检测到可领取的优惠券。")
        return 0

    print("检测到可领取：")
    for c in claimable:
        print(f"- {c.title}（{c.status}）")

    if args.dry_run:
        print("\n[dry-run] 未执行领取。")
        return 0

    user_input = input("\n如果确认领取，请输入 ok 并回车：").strip().lower()
    if user_input != "ok":
        print("已取消。")
        return 0

    client = McpClient()
    result = client.call_tool("auto-bind-coupons", {})
    content = result.get("content") or []
    text = ""
    if content and isinstance(content, list) and isinstance(content[0], dict):
        text = content[0].get("text") or ""
    print("\n[领取结果]")
    print(text.strip() or result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


