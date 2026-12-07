"""把项目同步到远程服务器并执行部署脚本。

用法：
  # 完整部署（需要服务器能访问镜像仓库，或已准备好 BASE_IMAGE + WHEELS_DIR）
  python scripts/deploy_remote.py --host <server-ip> --user root --password 'xxx' \
      --remote-dir /opt/private-rag

  # 离线环境只更新代码：不上传 wheels，基于服务器上已有镜像叠加 app 代码
  python scripts/deploy_remote.py --host <server-ip> --user root --password 'xxx' \
      --remote-dir /opt/private-rag --code-only \
      --base-image localhost/private-rag:trace-20261207

不会覆盖服务器上的 .env（API Key 由用户自己填写）。
"""
from __future__ import annotations

import argparse
import posixpath
from pathlib import Path

import paramiko

LOCAL = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", "data", ".venv", "venv", ".workbuddy"}
SKIP_FILES = {".env", "deploy_remote.py"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--remote-dir", default="/opt/private-rag")
    ap.add_argument("--base-image", default="")
    ap.add_argument("--wheels-dir", default="")
    ap.add_argument(
        "--code-only",
        action="store_true",
        help="只更新代码：跳过 wheels 上传，执行 scripts/deploy_layered.sh（需配合 --base-image）",
    )
    args = ap.parse_args()

    skip_dirs = set(SKIP_DIRS)
    if args.code_only:
        skip_dirs.add("wheels")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(args.host, args.port, args.user, args.password, timeout=20)
    sftp = client.open_sftp()

    def mkdirs(path: str) -> None:
        parts = path.strip("/").split("/")
        cur = ""
        for part in parts:
            cur += "/" + part
            try:
                sftp.stat(cur)
            except FileNotFoundError:
                sftp.mkdir(cur)

    mkdirs(args.remote_dir)
    uploaded = 0
    for path in LOCAL.rglob("*"):
        rel = path.relative_to(LOCAL)
        if any(part in skip_dirs for part in rel.parts[:-1]):
            continue
        if path.is_dir() or path.name in SKIP_FILES or path.name.endswith(".pyc"):
            continue
        remote = posixpath.join(args.remote_dir, rel.as_posix())
        for attempt in range(3):
            try:
                mkdirs(posixpath.dirname(remote))
                sftp.put(str(path), remote)
                break
            except OSError as exc:
                print(f"重试上传 {remote}: {exc}")
                if attempt == 2:
                    raise
        uploaded += 1
    sftp.close()
    print(f"已上传 {uploaded} 个文件到 {args.remote_dir}:{args.host}")

    env_prefix = ""
    if args.base_image:
        env_prefix += f"BASE_IMAGE={args.base_image} "
    if args.wheels_dir:
        env_prefix += f"WHEELS_DIR={args.wheels_dir} "
    script = "scripts/deploy_layered.sh" if args.code_only else "scripts/deploy.sh"
    cmd = f"cd {args.remote_dir} && chmod +x {script} && {env_prefix}bash {script}"
    _, stdout, stderr = client.exec_command(cmd, timeout=900)
    print(stdout.read().decode(errors="replace"))
    err = stderr.read().decode(errors="replace")
    if err.strip():
        print("STDERR:", err)
    client.close()


if __name__ == "__main__":
    main()
