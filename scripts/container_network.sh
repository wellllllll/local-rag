# 被部署脚本加载。优先采用调用者传入的 APP_NETWORK，再读取部署目录的 .env。
network_from_file=$(sed -nE 's/^[[:space:]]*APP_NETWORK[[:space:]]*=[[:space:]]*([^[:space:]]+)[[:space:]]*$/\1/p' .env | tail -n 1)
case "${APP_NETWORK:-${network_from_file:-bridge}}" in
  bridge)
    container_network_args=(-p "$PORT:8000")
    ;;
  host)
    if [ "$PORT" != 8000 ]; then
      echo "APP_NETWORK=host 时应用直接监听 8000，请设置 APP_PORT=8000" >&2
      exit 1
    fi
    container_network_args=(--network host)
    ;;
  *)
    echo "APP_NETWORK 仅支持 bridge 或 host" >&2
    exit 1
    ;;
esac
