#!/usr/bin/env bash
# 在无法访问公网镜像仓库的内网环境中，用本机 yum 源制作 Python 3.9 基础镜像。
# 仅在服务器上执行一次；之后正常部署用 BASE_IMAGE=cclinux-python:3.9。
set -euo pipefail
ROOT="${ROOT:-/opt/rag-root}"
IMAGE="${IMAGE:-cclinux-python:3.9}"

echo "==> 用 yum 制作根文件系统 $ROOT"
yum --setopt=install_weak_deps=False --installroot="$ROOT" -y install \
  bash coreutils python3 python3-pip tar gzip

echo "==> 导入为容器镜像 $IMAGE"
tar -C "$ROOT" -cf /tmp/rag-root.tar .
podman import /tmp/rag-root.tar "$IMAGE"
rm -f /tmp/rag-root.tar

podman run --rm "$IMAGE" python3 --version
echo "基础镜像 $IMAGE 就绪"
