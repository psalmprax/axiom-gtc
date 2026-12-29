#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p bin/linux-x86_64
${CC:-gcc} -O3 -std=c11 -shared -fPIC -ffp-contract=off -fno-fast-math \
  -Wall -Wextra -Werror stream.c -o bin/linux-x86_64/libr40_stream.so -lm
