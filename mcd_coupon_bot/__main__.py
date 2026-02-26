from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print(
            "用法：\n"
            "  python -m mcd_coupon_bot scan [--notify]\n"
            "  python -m mcd_coupon_bot claim\n"
        )
        return 0

    cmd, *rest = argv
    if cmd == "scan":
        from mcd_coupon_bot.scan import main as scan_main

        sys.argv = ["scan", *rest]
        return scan_main()
    if cmd == "claim":
        from mcd_coupon_bot.claim import main as claim_main

        sys.argv = ["claim", *rest]
        return claim_main()

    print(f"未知命令：{cmd}\n运行 `python -m mcd_coupon_bot --help` 查看用法。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


