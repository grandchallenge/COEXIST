#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for d in experiments/CX-004 experiments/CX-005; do
  (cd "$d"; sha256sum -c SHA256SUMS; python3 experiment.py --test)
done
mkdocs build --strict
