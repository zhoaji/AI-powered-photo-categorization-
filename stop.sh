#!/usr/bin/env bash
set -euo pipefail

# 可选：传入端口参数（如 ./stop.sh 8090）或环境变量 PORT=8090，仅停止指定端口；
# 不传参数时停止本项目全部 uvicorn 服务进程。
TARGET_PORT="${1:-${PORT:-}}"

find_pids() {
  local matches
  matches="$(pgrep -af '[u]vicorn src\.api\.main:app' || true)"
  if [[ -z "$matches" ]]; then
    return 0
  fi

  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    local pid cmd
    pid="${line%% *}"
    cmd="${line#* }"
    # 排除当前脚本自身
    [[ "$pid" == "$$" ]] && continue
    if [[ -n "$TARGET_PORT" ]]; then
      if [[ "$cmd" =~ --port[[:space:]=]+${TARGET_PORT}([[:space:]]|$) ]]; then
        echo "$pid"
      fi
    else
      echo "$pid"
    fi
  done <<< "$matches"
}

PIDS="$(find_pids || true)"

if [[ -z "$PIDS" ]]; then
  if [[ -n "$TARGET_PORT" ]]; then
    echo "[INFO] 未发现监听端口 ${TARGET_PORT} 的照片分类服务。"
  else
    echo "[INFO] 当前没有正在运行的照片分类服务。"
  fi
  exit 0
fi

echo "正在停止照片分类服务:"
while IFS= read -r pid; do
  [[ -z "$pid" ]] && continue
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || echo "unknown")"
  echo "  - PID ${pid}: ${cmd}"
  kill -TERM "$pid" 2>/dev/null || true
done <<< "$PIDS"

# 最多等待 15 秒优雅退出（服务收到 SIGTERM 后会立即中断扫描任务、刷写 LanceDB 并执行 SQLite WAL TRUNCATE 落盘）
for _ in $(seq 1 60); do
  ALIVE=""
  while IFS= read -r pid; do
    [[ -z "$pid" ]] && continue
    if kill -0 "$pid" 2>/dev/null; then
      ALIVE="${ALIVE}${pid}"$'\n'
    fi
  done <<< "$PIDS"
  [[ -z "$ALIVE" ]] && break
  sleep 0.25
done

# 若仍有进程未退出，则强制结束
FORCE_COUNT=0
while IFS= read -r pid; do
  [[ -z "$pid" ]] && continue
  if kill -0 "$pid" 2>/dev/null; then
    echo "  [WARN] PID ${pid} 未及时退出，发送 SIGKILL 强制停止..."
    kill -KILL "$pid" 2>/dev/null || true
    FORCE_COUNT=$((FORCE_COUNT + 1))
  fi
done <<< "$PIDS"

echo "[OK] 照片分类服务已全部停止。"
