#!/bin/sh
# Build or independently reproduce the repository's Linux x86_64 native CLI.
set -eu
cd "$(dirname "$0")"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || { echo 'This artifact recipe targets Linux x86_64 only.' >&2; exit 1; }
python3 verify_geometry.py
mode=${1:-build}
[ "$#" -le 1 ] || exit 2
case "$mode" in build|--check) ;; *) echo 'Usage: build.sh [--check]' >&2; exit 2;; esac
out=bin/linux-x86_64/css64
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
export LC_ALL=C SOURCE_DATE_EPOCH=0
${CC:-cc} -O3 -std=c11 -Wall -Wextra -Werror -Wl,--build-id=none -s -o "$work/css64" css64.c -lm
if [ "$mode" = --check ]; then
    cmp "$work/css64" "$out"
else
    mkdir -p "$(dirname "$out")"
    install -m 755 "$work/css64" "$out"
fi
sha256sum "$out"
