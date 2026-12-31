#!/usr/bin/env bash
set -euo pipefail
. "$(dirname "$0")/env.sh"

fail() {
  echo "$*" >&2
  exit 1
}

usage="использование: scripts/tiny-vanya.sh [--check]"
template="scripts/server-tiny-vanya.json"
config="$VOCA_ROOT/.local/server-tts.json"
python="$VOCA_ROOT/agent/.venv/bin/python"

prepare() {
  mkdir -p "$VOCA_ROOT/.local"
  envsubst '${VOCA_MODELS_DIR} ${VOCA_TTS_PORT}' <"$VOCA_ROOT/$template" >"$config"

  [ -x "$python" ] || fail "нет agent/.venv/bin/python: (cd agent && uv sync --locked)"
  model="$(jq -r '.models[0].path' "$config")"
  for file in "$model" "${model%.onnx}.json"; do
    [ -f "$file" ] || fail "модель $file не найдена: scripts/fetch.sh"
  done
  port="$(jq -r .port "$config")"
  if [ -n "$(ss -Hltn "sport = :$port")" ]; then
    fail "порт $port занят — порт сервера Tiny Vanya из $template"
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
exec "$python" -m voca.tts.server --config "$config"
