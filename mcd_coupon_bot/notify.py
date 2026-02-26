from __future__ import annotations

import subprocess


def macos_notify(title: str, message: str) -> None:
    """
    Best-effort macOS Notification Center notification.
    No-op if osascript fails.
    """
    title = (title or "").replace('"', '\\"')
    message = (message or "").replace('"', '\\"')
    script = f'display notification "{message}" with title "{title}"'
    try:
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
    except Exception:
        return


