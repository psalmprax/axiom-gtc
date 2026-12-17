#!/usr/bin/env bash
# Restrict hosted Ubuntu package operations to signed distribution sources,
# excluding unrelated preconfigured third-party repositories.
set -euo pipefail
opts=()
if [[ -f /etc/apt/sources.list.d/ubuntu.sources ]]; then
  opts=(-o Dir::Etc::sourcelist=/etc/apt/sources.list.d/ubuntu.sources -o Dir::Etc::sourceparts=-)
fi
sudo apt-get "${opts[@]}" -o Acquire::Retries=3 update
sudo apt-get "${opts[@]}" -o Acquire::Retries=3 install -y "$@"
