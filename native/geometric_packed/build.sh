#!/bin/sh
set -eu
cd "$(dirname "$0")"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || exit 1
mode=${1:-build}
case "$mode" in build|--check) ;; *) exit 2;; esac
out=bin/linux-x86_64/libgeometric_packed.so
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
export LC_ALL=C SOURCE_DATE_EPOCH=0
${CC:-cc} -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared -Wl,--build-id=none -s -o "$work/libgeometric_packed.so" geometric_packed.c -lm
if [ "$mode" = --check ]; then cmp "$work/libgeometric_packed.so" "$out"; else mkdir -p "$(dirname "$out")"; install -m 755 "$work/libgeometric_packed.so" "$out"; fi
sha256sum "$out"
