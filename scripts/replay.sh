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
    assert a.files==b.files
    exact=0
    for k in a.files:
        x,y=a[k],b[k]
        assert x.shape==y.shape and x.dtype==y.dtype, k
        if np.array_equal(x,y):
            exact+=1
            continue
        # Regression solves use platform-dependent BLAS/LAPACK. Require tight
        # numeric agreement, never tolerate changed discrete results or seed IDs.
        assert name=='raw.npz' and x.dtype.kind=='f', k
        print('NUMERICAL DELTA', k, float(np.max(np.abs(x-y))))
        # All non-model arrays include aggregate policy decisions; the bound is
        # much smaller than the smallest change in any count-derived metric.
        np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-8 if k=="models" else 1e-10,err_msg=k)
    print('REPLAY', name, 'exact arrays',exact,'of',len(a.files))
PY
  )
  rm -rf "$tmp"
done
