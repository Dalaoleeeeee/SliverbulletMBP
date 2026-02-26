## 麦当劳优惠券：每天 10 点扫描，确认后再领取

### 目标
- **每天上午 10:00** 自动扫描“可领取优惠券”，并弹出 macOS 通知提醒你
- **不会自动领取**：只有你手动执行领取命令并输入 `ok` 才会一键领券

### 前置条件
- Cursor 已配置好 `mcd-mcp`，并且 `~/.cursor/mcp.json` 中 `Authorization` 形如：`Bearer YOUR_MCP_TOKEN`
- 本机有 Python3

### 安装依赖

#### 领券工具（轻量，推荐）

```bash
cd /Users/dalaolee/SliverBullet
python3 -m pip install -r requirements-coupon-bot.txt
```

#### 训练/推理环境（PyTorch 三件套固定版本）

建议显式使用官方 PyPI 源，避免镜像偶发下载到 0 字节导致 hash 校验失败：

```bash
cd /Users/dalaolee/SliverBullet
python3 -m pip install -r requirements.txt -i https://pypi.org/simple --no-cache-dir
```

### 手动运行（先试跑）

```bash
cd /Users/dalaolee/SliverBullet
python3 -m mcd_coupon_bot scan --notify
python3 -m mcd_coupon_bot claim
```

### 安装每天 10 点定时扫描（macOS launchd）

```bash
cd /Users/dalaolee/SliverBullet
bash scripts/install_launchd.sh
```

- 日志目录：`~/Library/Logs/mcd-coupon-bot/`
- 卸载：

```bash
bash scripts/uninstall_launchd.sh
```

### 安全说明
- 脚本默认从 `~/.cursor/mcp.json` 读取 `Authorization`（不会写入仓库）。
- 也可以用环境变量覆盖：`MCD_MCP_AUTHORIZATION="Bearer ..."`。


