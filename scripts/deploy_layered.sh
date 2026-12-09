#!/usr/bin/env bash
# 离线环境的「只更新代码」部署：基于服务器上已存在的镜像叠加 app 代码，不联网装依赖。
#
# 适用于无法访问 Docker Hub / PyPI 的服务器（依赖版本与 requirements.txt 一致时）。
# 用法：
#   BASE_IMAGE=localhost/private-rag:trace-20261207 bash scripts/deploy_layered.sh
# 可选：IMAGE（默认 private-rag:latest）、CONTAINER（默认 private-rag）、
#       APP_PORT（默认 8000）、KEEP_OLD=0（不保留旧容器）
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-private-rag:latest}"
CONTAINER="${CONTAINER:-private-rag}"
PORT="${APP_PORT:-8000}"
BASE_IMAGE="${BASE_IMAGE:?请通过 BASE_IMAGE 指定服务器上已存在的镜像}"
KEEP_OLD="${KEEP_OLD:-1}"
OLD="${CONTAINER}-previous"

if [ ! -f .env ]; then
  echo "缺少 .env，请先创建并填写 LLM_BASE_URL、LLM_MODEL、LLM_API_KEY"
  exit 1
fi

mkdir -p data/uploads data/chroma
source scripts/container_network.sh

cat > Dockerfile.layered <<EOF
FROM ${BASE_IMAGE}
RUN python3 -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('/app/app').rglob('__pycache__')]"
COPY app /app/app
COPY sitecustomize.py /app/sitecustomize.py
EOF

echo "==> 构建镜像 $IMAGE（基础镜像 $BASE_IMAGE，仅替换代码）"
docker build -f Dockerfile.layered -t "$IMAGE" .

echo "==> 替换旧容器"
if docker inspect "$CONTAINER" >/dev/null 2>&1; then
  if [ "$KEEP_OLD" = "1" ]; then
    docker rm -f "$OLD" >/dev/null 2>&1 || true
    docker rename "$CONTAINER" "$OLD"
    docker stop "$OLD" >/dev/null 2>&1 || true
    echo "旧容器已保留为 $OLD（停止状态），回滚：docker rm -f $CONTAINER && docker rename $OLD $CONTAINER && docker start $CONTAINER"
  else
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  fi
fi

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
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  if curl -fsS -m 5 "http://127.0.0.1:$PORT/api/health"; then
    echo
    exit 0
  fi
  sleep 2
done
echo "（健康检查未通过，请查看 docker logs $CONTAINER）"
exit 1
