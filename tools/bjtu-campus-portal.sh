#!/usr/bin/env bash
set -u

CONFIG_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/bjtu-campus-portal.conf"
PORTAL_URL="http://10.10.43.3/drcom/login"

setup_credentials() {
  local account password temp_file

  mkdir -p "$(dirname "$CONFIG_FILE")"
  umask 077

  read -r -p "校园网账号: " account
  read -r -s -p "校园网密码: " password
  printf '\n'

  if [[ -z "$account" || -z "$password" ]]; then
    printf '账号或密码为空，配置未修改。\n' >&2
    return 1
  fi

  temp_file="$(mktemp "${CONFIG_FILE}.XXXXXX")" || return 1
  if ! printf '%s\n%s\n' "$account" "$password" >"$temp_file"; then
    unlink "$temp_file"
    return 1
  fi
  chmod 600 "$temp_file"
  mv "$temp_file" "$CONFIG_FILE"
  printf '凭据已保存到 %s（仅当前用户可读）。\n' "$CONFIG_FILE"
}

if [[ "${1:-}" == "--setup" ]]; then
  setup_credentials || exit 1
fi

if [[ ! -r "$CONFIG_FILE" ]]; then
  printf '未找到校园网凭据文件 %s，跳过自动登录。\n' "$CONFIG_FILE" >&2
  exit 0
fi

{
  IFS= read -r BJTU_USER || true
  IFS= read -r BJTU_PASS || true
} <"$CONFIG_FILE"

if [[ -z "${BJTU_USER:-}" || -z "${BJTU_PASS:-}" ]]; then
  printf '校园网凭据为空，跳过自动登录。\n' >&2
  exit 0
fi

for ((attempt = 1; attempt <= 90; attempt++)); do
  if /usr/sbin/ip -4 -o addr show dev wlan1 2>/dev/null | grep -q 'inet '; then
    break
  fi
  sleep 2
done

if ! /usr/sbin/ip -4 -o addr show dev wlan1 2>/dev/null | grep -q 'inet '; then
  printf '等待 wlan1 获取 IPv4 地址超时。\n' >&2
  exit 1
fi

timestamp="$(date +%s%3N)"
if ! printf '%s' "$BJTU_PASS" | curl --noproxy '*' --silent --show-error --fail \
  --connect-timeout 5 --max-time 15 \
  --data-urlencode "callback=dr${timestamp}" \
  --data-urlencode "DDDDD=${BJTU_USER}" \
  --data-urlencode 'upass@-' \
  --data-urlencode "0MKKey=123456" \
  --data-urlencode "R1=0" \
  --data-urlencode "R2=0" \
  --data-urlencode "R3=0" \
  --data-urlencode "R6=0" \
  --data-urlencode "para=00" \
  --data-urlencode "v6ip=" \
  --data-urlencode "terminal_type=1" \
  --data-urlencode "lang=zh-cn" \
  --data-urlencode "jsVersion=4.X" \
  --data-urlencode "v=1" \
  --data-urlencode "_=${timestamp}" \
  "$PORTAL_URL" >/dev/null; then
  printf '校园网门户登录请求失败。\n' >&2
  exit 1
fi

printf '校园网门户登录请求已发送。\n'
