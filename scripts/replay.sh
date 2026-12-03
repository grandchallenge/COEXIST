#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
for d in experiments/CX-004 experiments/CX-005; do
  tmp=$(mktemp -d)
  (cd "$d"; python3 experiment.py --out "$tmp"; python3 - "$tmp" <<'PY'
import sys,numpy as np
from pathlib import Path
name='training.npz' if Path('results/training.npz').exists() else 'raw.npz'
with np.load(Path('results')/name) as a, np.load(Path(sys.argv[1])/name) as b:
    assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
    print('EXACT REPLAY', name, len(a.files))
PY
  )
  rm -rf "$tmp"
done
