#!/usr/bin/env bash
set -euo pipefail
. "$(dirname "$0")/env.sh"

fail() {
  echo "$*" >&2
  exit 1
}

usage="использование: scripts/tinyasr.sh [--check]"
template="scripts/server-tinyasr.json"
config="$VOCA_ROOT/.local/server.json"
python="$VOCA_ROOT/agent/.venv/bin/python"

prepare() {
  mkdir -p "$VOCA_ROOT/.local"
  envsubst '${VOCA_MODELS_DIR} ${VOCA_TINYASR_LIB} ${VOCA_AUDIO_PORT}' <"$VOCA_ROOT/$template" >"$config"

  "$VOCA_ROOT/scripts/tinyasr-build.sh" --check >/dev/null || exit 1
  [ -f "$VOCA_TINYASR_LIB" ] || fail "VOCA_TINYASR_LIB=$VOCA_TINYASR_LIB не найден: scripts/tinyasr-build.sh"
  [ -x "$python" ] || fail "нет agent/.venv/bin/python: (cd agent && uv sync --locked)"
  while read -r model; do
    [ -f "$model" ] || fail "модель $model не найдена: scripts/fetch.sh"
  done < <(jq -r '.vad_path, .models[].path' "$config")
  port="$(jq -r .port "$config")"
  if [ -n "$(ss -Hltn "sport = :$port")" ]; then
    fail "порт $port занят — порт сервера TinyASR из $template"
  fi
}

[ "$#" -le 1 ] || fail "$usage"
case "${1:-}" in
  "") ;;
  --check)
    prepare
    exit 0
    ;;
  *) fail "$usage" ;;
esac

prepare
exec "$python" -m voca.stt.server --config "$config"
