from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import requests


DEFAULT_MCP_URL = "https://mcp.mcd.cn/mcp-servers/mcd-mcp"
DEFAULT_CURSOR_MCP_JSON = Path.home() / ".cursor" / "mcp.json"


class McpError(RuntimeError):
    pass


def _ensure_bearer(value: str) -> str:
    v = (value or "").strip()
    if not v:
        return v
    if v.lower().startswith("bearer "):
        return v
    return f"Bearer {v}"


def load_authorization_header(
    *,
    cursor_mcp_json_path: Path = DEFAULT_CURSOR_MCP_JSON,
) -> str:
    """
    Returns the value for the HTTP header: Authorization: <value>

    Priority:
    1) env MCD_MCP_AUTHORIZATION (full value; if not startswith 'Bearer ', prefix it)
    2) ~/.cursor/mcp.json -> mcpServers.mcd-mcp.headers.Authorization
    """
    env_val = os.getenv("MCD_MCP_AUTHORIZATION")
    if env_val:
        return _ensure_bearer(env_val)

    try:
        raw = json.loads(cursor_mcp_json_path.read_text(encoding="utf-8"))
        v = raw["mcpServers"]["mcd-mcp"]["headers"]["Authorization"]
        if not isinstance(v, str):
            raise TypeError("Authorization is not a string")
        return _ensure_bearer(v)
    except FileNotFoundError as e:
        raise McpError(
            f"未找到 Cursor MCP 配置文件：{cursor_mcp_json_path}。"
            "请设置环境变量 MCD_MCP_AUTHORIZATION 或在 Cursor 配置 mcd-mcp。"
        ) from e
    except Exception as e:
        raise McpError(
            f"读取/解析 {cursor_mcp_json_path} 失败：{e}。"
            "你可以改用环境变量 MCD_MCP_AUTHORIZATION。"
        ) from e


@dataclass(frozen=True)
class McpClient:
    url: str = DEFAULT_MCP_URL
    authorization: Optional[str] = None
    timeout_s: int = 15

    def _headers(self) -> Dict[str, str]:
        auth = self.authorization or load_authorization_header()
        return {"Authorization": auth, "content-type": "application/json"}

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
        try:
            resp = requests.post(
                self.url,
                headers=self._headers(),
                data=json.dumps(payload),
                timeout=self.timeout_s,
            )
        except Exception as e:
            raise McpError(f"请求 MCP 失败：{e}") from e

        # service sometimes returns 200 with JSON-RPC error; handle both.
        try:
            data = resp.json()
        except Exception:
            raise McpError(f"MCP 返回非 JSON（HTTP {resp.status_code}）：{resp.text[:500]}")

        if resp.status_code != 200:
            raise McpError(f"MCP HTTP {resp.status_code}：{json.dumps(data, ensure_ascii=False)[:800]}")

        if "error" in data:
            raise McpError(f"MCP JSON-RPC error：{json.dumps(data['error'], ensure_ascii=False)[:800]}")

        if "result" not in data:
            raise McpError(f"MCP 响应缺少 result：{json.dumps(data, ensure_ascii=False)[:800]}")

        return data["result"]


