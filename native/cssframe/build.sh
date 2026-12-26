#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p bin/linux-x86_64
LC_ALL=C cc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -Wl,--build-id=none -s cssframe.c -o bin/linux-x86_64/libcssframe.so
chmod 755 bin/linux-x86_64/libcssframe.so
