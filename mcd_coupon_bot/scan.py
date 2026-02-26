from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import List, Tuple

from mcd_coupon_bot.mcp_client import McpClient
from mcd_coupon_bot.notify import macos_notify
from mcd_coupon_bot.state import ScanState, today_yyyy_mm_dd


@dataclass(frozen=True)
class CouponItem:
    title: str
    status: str


_TITLE_RE = re.compile(r"优惠券标题：\s*(.+?)\s*(?:\\\\|$)")
_STATUS_RE = re.compile(r"状态：\s*(.+?)\s*(?:\\\\|$)")


def _extract_coupons(raw_text: str) -> List[CouponItem]:
    """
    Parses the text block returned by available-coupons.
    The server currently returns a markdown-ish text with lines like:
      - 优惠券标题：xxx \\
        状态：已领取 \\
    """
    titles = _TITLE_RE.findall(raw_text or "")
    statuses = _STATUS_RE.findall(raw_text or "")
    n = min(len(titles), len(statuses))
    items: List[CouponItem] = []
    for i in range(n):
        items.append(CouponItem(title=titles[i].strip(), status=statuses[i].strip()))
    return items


def _is_claimable(status: str) -> bool:
    s = (status or "").strip()
    if not s:
        return False
    # 以“已领取/不可领取/已失效”等视为不可领
    not_claim = ["已领取", "不可领取", "已失效", "已过期", "不可用", "已使用"]
    if any(x in s for x in not_claim):
        return False
    # 常见可领状态
    yes_claim = ["可领取", "可领", "未领取", "待领取", "可用"]
    if any(x in s for x in yes_claim):
        return True
    # 默认：保守起见，当成不可领（避免误报）
    return False


def scan_available_coupons() -> Tuple[str, str, List[CouponItem], List[CouponItem]]:
    client = McpClient()
    result = client.call_tool("available-coupons", {})
    content = result.get("content") or []
    text = ""
    if content and isinstance(content, list) and isinstance(content[0], dict):
        text = content[0].get("text") or ""

    items = _extract_coupons(text)
    claimable = [c for c in items if _is_claimable(c.status)]

    summary = f"总数 {len(items)}，可领取 {len(claimable)}"
    if claimable:
        top = "、".join([c.title for c in claimable[:6]])
        summary += f"：{top}"
        if len(claimable) > 6:
            summary += "…"

    return summary, text, items, claimable


def main() -> int:
    ap = argparse.ArgumentParser(description="每天扫描麦当劳麦麦省可领取优惠券（仅提醒，不自动领取）")
    ap.add_argument("--notify", action="store_true", help="用 macOS 通知中心弹出提醒")
    ap.add_argument("--always-notify", action="store_true", help="忽略“一天一次”限制（调试用）")
    args = ap.parse_args()

    state = ScanState.load()
    summary, raw_text, _items, claimable = scan_available_coupons()
    state.mark_scanned(summary=summary, raw_text=raw_text)
    state.save()

    print(f"[scan] {summary}")
    if claimable:
        for c in claimable:
            print(f"- {c.title}（{c.status}）")

    if args.notify:
        if args.always_notify or (state.last_notified_date != today_yyyy_mm_dd()):
            title = "麦当劳优惠券扫描"
            message = summary
            macos_notify(title, message[:180])
            state.mark_notified_today()
            state.save()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


