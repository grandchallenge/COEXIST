# COEXIST | Mathematics of Coexistence

A Grand Challenge Labs research programme investigating mutually empowering agency through computational experiment, mathematical explanation and constructive verification.

We recognize agency through its expression and meaning through relationships. We seek to empower agency and refuse trapped suffering without presupposing a theory of consciousness.

[Research exposition](docs/index.md) · [Experimental evidence](docs/evidence.md) · [Next experiment](docs/cx-006.md) · [Continuity](handoffs/COEXIST/README.md)

**Evidence status:** CX-004 and CX-005 are original retained exploratory simulations. CX-001–003 original artifacts are missing; historical observations are not independently replayable until recovery or explicitly labelled reconstruction. No mathematical certification, consciousness inference or claim of general neural alignment follows from these experiments.

## Reproduce
Python 3.10, NumPy 1.26.4. Run `python -m pip install -r requirements.txt` and `bash scripts/verify.sh`. For baseline replay (exact CX-004; CX-005 regression coefficients must match to absolute tolerance 1e-8, relative tolerance 1e-10 across BLAS implementations; all outcome arrays use atol/rtol 1e-10 and all discrete arrays remain exact), run `bash scripts/replay.sh`. Build exposition with `mkdocs build --strict`.
