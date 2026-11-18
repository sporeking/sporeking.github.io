#!/usr/bin/env bash
# 一键预览：编译全站 + 本地 HTTP 服务 + 自动打开浏览器
# 用法：./preview.sh [端口，默认 8000]
set -euo pipefail

cd "$(dirname "$0")"
PORT="${1:-8000}"

if ! command -v scryer-prolog >/dev/null 2>&1; then
  echo "请先安装 Scryer Prolog，并确认 scryer-prolog 在 PATH 中。" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "错误：未找到 python3，无法启动本地预览服务。" >&2
  exit 1
fi

echo "==> 编译全站 (make html) ..."
make html

echo "==> 本地预览：http://localhost:${PORT} （按 Ctrl+C 停止）"

# 后台起服务，退出时自动回收
python3 -m http.server "$PORT" --directory _site &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' INT TERM EXIT

# 尝试自动打开浏览器，失败也不影响服务
URL="http://localhost:${PORT}"
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
  open "$URL" >/dev/null 2>&1 || true
elif command -v powershell.exe >/dev/null 2>&1; then
  powershell.exe -NoProfile -Command Start-Process "$URL" >/dev/null 2>&1 || true
fi

wait $SERVER_PID
