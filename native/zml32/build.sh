#!/bin/sh
set -eu
cd "$(dirname "$0")"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || { echo 'This artifact recipe targets Linux x86_64 only.' >&2; exit 1; }
mode=${1:-build}
[ "$#" -le 1 ] || exit 2
case "$mode" in build|--check) ;; *) echo 'Usage: build.sh [--check]' >&2; exit 2;; esac
out=bin/linux-x86_64/libzml32.so
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
export LC_ALL=C SOURCE_DATE_EPOCH=0
${CC:-cc} -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared -Wl,--build-id=none -s -o "$work/libzml32.so" zml32.c
if [ "$mode" = --check ]; then cmp "$work/libzml32.so" "$out"
else mkdir -p "$(dirname "$out")"; install -m 755 "$work/libzml32.so" "$out"; fi
sha256sum "$out"
