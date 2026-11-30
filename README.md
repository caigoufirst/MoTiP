# MoTiP

**Motif-conditioned Virtual Tissue Perturbation** in computational pathology.

MoTiP uses local tissue motifs to define where and what to perturb, compares
complementary perturbations under controlled conditions, and remeasures model
inputs to explain the resulting response. The paper evaluates these principles
with fixed prognostic models. Exact additive contribution accounting applies to
the fitted additive score used in those experiments.

This repository contains the research code and analysis configurations for
**MoTiP: Motif-conditioned virtual tissue perturbation in computational
pathology**. The manuscript snapshot is recorded in
`provenance/PAPER_IDENTITY.json`. A code license and final paper citation remain
to be specified; see [license status](LICENSE_STATUS.txt).

Repository: [caigoufirst/MoTiP](https://github.com/caigoufirst/MoTiP).
Private submission snapshot: `v0.1.0`.

The implementation is not publicly available at initial submission. We plan to
release the source code, training and evaluation configurations, and
reproducibility materials upon publication, subject to applicable third-party
license restrictions.

## Start here

Use Python **3.11** and a C++17 compiler (`g++`). The numerical example and checks
run on the CPU and need neither patient data nor encoder weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/checks-pinned.txt
python scripts/validate_release.py
python scripts/demo.py --output /tmp/motip-example
python scripts/run_checks.py --output /tmp/motip-checks
```

Output directories must be new. The pinned environment was tested locally;
installation from a clean public package index was not tested in this release.
See [environment notes](environments/README.md) for the full WSI pipeline.

The demo builds a small synthetic regional graph, edits the same instance in four
states, remeasures inputs, verifies actual restoration, and reports target and
other-input contributions. Its illustrative coefficients and numbers are not
paper results. The checks exercise the archived gastric decoder/noise modules
and execute the original PAAD and COAD numerical fixtures in isolated copies of
the source code.

## Code organization

| Directory | Purpose |
|---|---|
| `workflows/paad/code/` | Frozen PAAD V2 algorithms and staged pipeline |
| `workflows/coad/code/local_method/` | Independent COAD implementation |
| `reference/gastric/` | Original STAD and IHGC experiment source snapshots, grouped by task |
| `protocols/` | Original method configurations, analysis locks and execution amendments |
| `configs/` | Editable input-path templates for a new workspace |
| `scripts/` | Safe local preparation, demo, checks and package validation |
| `environments/` | Recorded study environments and tested check dependencies |
| `provenance/` | Per-file source hashes and the explicit COAD path adapter |
| `validation/` | Results of the release checks |

The study implementations are preserved separately. PAAD V2 and COAD use
different, recorded training-side target selection rules; one implementation
must not be substituted for the other when reproducing a published result.
Historical state and arm identifiers are retained in code, with the paper names
mapped in [terminology](docs/TERMINOLOGY.md).

## Reproduction and reading guide

- [中文说明](README_zh.md)
- [Paper experiments and source files](docs/PAPER_TO_CODE.md)
- [Target selection, thresholds and tie handling](docs/TARGET_SELECTION.md)
- [Reproduction levels and required inputs](docs/REPRODUCING.md)
- [Release scope and changes](docs/RELEASE_NOTES.md)
- [License status and third-party components](LICENSE_STATUS.txt)

Raw slides, individual clinical tables, IHGC images, encoder/model weights and
large cached graphs are not distributed in this package. Historical scripts in
`reference/` retain their original paths and write guards for traceability; they
are not general-purpose launchers. Replaying the full patient experiments
requires the corresponding data and frozen assets, as detailed in the guide.

The manuscript and production runs were not changed during this code release.
