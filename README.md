<p align="center"><img src="assets/logotipo-permeaflow.png" alt="PermeaFlow" width="420"></p>

# PermeaFlow

A Python toolkit for auditing membrane permeability calculations from
molecular dynamics simulations. PermeaFlow places blocking audit gates
before production — molecular identity by InChIKey round trip,
microstate and charge, CGenFF parameter penalties — and couples them
to gated WHAM, Hummer position-dependent diffusivity and
inhomogeneous solubility–diffusion (ISD) analysis, with every
convention recorded in an audit trail.

In the reference case, replaying 138 umbrella-sampling records
reproduced the archived diffusivity profile byte-for-byte
(P_eff = 0.090785 cm/s), while imposing a 50 ps autocorrelation cap
alone increased the estimated permeability by 156.84%. PermeaFlow
exists so that such conventions are detected and recorded, not
rediscovered years later.

## Installation

Requires Python ≥ 3.11. Network access is needed to fetch
dependencies (NumPy, SciPy, PyYAML; RDKit optional for the identity
gate).

```bash
pip install .
pip install ".[identity]"   # optional RDKit identity gate
```

## Quickstart

```bash
permeaflow replay --demo --run-dir runs/demo
permeaflow audit --config config.yaml
permeaflow plan --config config.yaml --dry-run
permeaflow analyze --config config.yaml
permeaflow report --config config.yaml
```

`replay --public DATA --run-dir runs/public` reproduces the published
profiles from the public data package (`DATA` is its `data/`
subfolder). See `docs/manual-usuario.pdf` for the full user manual and
`docs/supporting-information.pdf` for statistical details, tutorials
and benchmarks.

## Audit gates

P1 identity · P2 microstate/charge · P3 CGenFF penalties ·
P4 assembled system · P5 window overlap · P6 pre-registered
convergence · P7 idempotent resumption. A failed gate stops the flow
with an actionable message; skipping requires a recorded
justification, never a silent correction. The primary diffusivity
estimator integrates the positional autocorrelation to the last sample
before its first negative crossing, with no lag cap by default.

## Citation

Ferreira, F. J. de N.; Machado, T. M.; Guilhon-Simplicio, F.
*PermeaFlow: A Python Toolkit for Auditing Membrane Permeability
Calculations from Molecular Dynamics Simulations*, version 0.2.2,
2026. See `CITATION.cff`.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
