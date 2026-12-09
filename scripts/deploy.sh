#!/usr/bin/env bash
# 在服务器上执行：构建镜像并启动容器（兼容 docker / podman 的 docker CLI）
# 可选环境变量：BASE_IMAGE（基础镜像）、WHEELS_DIR（离线 wheel 目录，设置后不走网络装依赖）
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="private-rag:latest"
CONTAINER="private-rag"
PORT="${APP_PORT:-8000}"
BASE_IMAGE="${BASE_IMAGE:-python:3.11-slim}"
WHEELS_DIR="${WHEELS_DIR:-}"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "已生成 .env，请填写 LLM_BASE_URL、LLM_MODEL 和 LLM_API_KEY 后执行：docker restart $CONTAINER（配置挂载，重启即可生效）"
fi

mkdir -p data/uploads data/chroma
source scripts/container_network.sh

echo "==> 构建镜像 $IMAGE（基础镜像 $BASE_IMAGE）"
docker build \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg WHEELS_DIR="$WHEELS_DIR" \
  -t "$IMAGE" .

echo "==> 替换旧容器"
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

echo "==> 启动容器，端口 $PORT"
docker run -d --name "$CONTAINER" \
  --restart unless-stopped \
  "${container_network_args[@]}" \
  -v "$(pwd)/.env:/app/.env:ro" \
  -v "$(pwd)/data:/app/data" \
  "$IMAGE"

echo "==> 容器状态"
docker ps --filter "name=$CONTAINER" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

echo "==> 健康检查"
sleep 3
curl -sS "http://127.0.0.1:$PORT/api/health" || echo "（容器仍在启动，稍后重试）"
