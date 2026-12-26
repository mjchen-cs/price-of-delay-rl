#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/checks"
for f in check_*.py; do echo "== $f"; python "$f"; done
