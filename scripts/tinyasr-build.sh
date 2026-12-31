#!/usr/bin/env bash
set -euo pipefail
. "$(dirname "$0")/env.sh"

COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
RUST=1.99.1

fail() {
  echo "$*" >&2
  exit 1
}

usage="использование: scripts/tinyasr-build.sh [--check]"

dir="$VOCA_APPS_DIR/tinyasr/$COMMIT"
lib="$dir/libtinyasr.so"
build="$dir/BUILD.json"

digest() {
  sha256sum "$1" | cut -d' ' -f1
}

verify() {
  local commit rust sum
  [ -f "$lib" ] || fail "$lib не найден: scripts/tinyasr-build.sh"
  [ -f "$build" ] || fail "$build не найден: scripts/tinyasr-build.sh"
  commit="$(jq -r .commit "$build")" || fail "$build не читается: scripts/tinyasr-build.sh"
  rust="$(jq -r .rust "$build")"
  sum="$(jq -r .sha256 "$build")"
  [ "$commit" = "$COMMIT" ] || fail "$build: commit $commit вместо $COMMIT: scripts/tinyasr-build.sh"
  [ "$rust" = "$RUST" ] || fail "$build: rust $rust вместо $RUST: scripts/tinyasr-build.sh"
  [ "$(digest "$lib")" = "$sum" ] || fail "sha256 $lib не совпадает с $build: scripts/tinyasr-build.sh"
  echo "ok tinyasr $COMMIT"
}

[ "$#" -le 1 ] || fail "$usage"
case "${1:-}" in
  "") ;;
  --check)
    verify
    exit 0
    ;;
  *) fail "$usage" ;;
esac

if (verify) 2>/dev/null; then
  exit 0
fi

for tool in git cargo rustup; do
  command -v "$tool" >/dev/null || fail "$tool не найден в PATH"
done
rustup run "$RUST" cargo --version >/dev/null || fail "нет Rust $RUST: rustup toolchain install $RUST --profile minimal"

mkdir -p "$dir"
rm -rf "$dir/src"
git clone --filter=blob:none --no-checkout https://github.com/dkaraush/tinyasr "$dir/src"
git -C "$dir/src" sparse-checkout set --no-cone /src/ /include/ /Cargo.toml /LICENSE
git -C "$dir/src" checkout --detach "$COMMIT"
(cd "$dir/src" && cargo "+$RUST" rustc --release --features c-api --crate-type cdylib)
cp "$dir/src/target/release/libtinyasr.so" "$lib.part"
mv "$lib.part" "$lib"
jq -n --arg commit "$COMMIT" --arg rust "$RUST" --arg sha256 "$(digest "$lib")" \
  '{commit: $commit, rust: $rust, sha256: $sha256}' >"$build.part"
mv "$build.part" "$build"
verify
