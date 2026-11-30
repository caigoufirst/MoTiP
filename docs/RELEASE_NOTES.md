# MoTiP private submission snapshot

Code organization was completed on 2026-11-30. On 2026-12-01, the author requested
private GitHub storage during submission. Public release is planned upon paper
publication, subject to applicable third-party license restrictions.

Repository: https://github.com/caigoufirst/MoTiP
Private snapshot tag: `v0.1.0`

## Changes made during code organization

1. Collected the actual gastric source snapshot, PAAD V2 source, and the final
   received COAD source into separate, navigable directories.
2. Added the original gastric nonlinear analysis and external-runtime source,
   which were not fully represented by the initial shared-code directory.
3. Included the original target-selection generators, configurations, analysis
   locks, seeds and relevant COAD storage/I/O amendments.
4. Added explicit input-path templates, a new-workspace preparation command,
   a synthetic graph-edit example, unified numerical checks and a source audit.
5. Replaced only the COAD runtime's hardcoded bootstrap paths with explicit
   environment/configuration bindings. Function/class ASTs match the original;
   the source and packaged hashes and exact patch are recorded.
6. Added documentation mapping paper experiments and display names to the
   historical code, plus dependencies and reproduction boundaries.

There was no new patient experiment, retraining, target re-selection, changed
effect estimate, manuscript edit or figure change. The original run directories
and original source files remain unchanged. Legacy constants, aliases and
freeze-time status fields remain in the reference files for traceability.

## Validation

See `validation/NUMERICAL_CHECKS.json`, `validation/RELEASE_AUDIT.json` and
`validation/DEMO_RESULT.json`. The original PAAD/COAD suites and the gastric
primitive checks run on synthetic data. The demo uses illustrative fixed
coefficients rather than a paper model.

The first wrapper pass expected `MODEL_FIXTURES.json`, while the original PAAD
module writes `MODEL_COMPONENT_FIXTURES.json`. The underlying seven checks
passed. The wrapper name was corrected and the model suite was rerun through
the corrected entry. Both runs remain in the local audit trail; the final
validation points to the corrected receipt.

All copied Python source is validated with Python 3.11. Earlier parsing with
the host's Python 3.10 rejected legitimate 3.11 subscript syntax in two archived
gastric files; those scientific files were not rewritten.

## Publication status

The repository contains research source code, analysis configurations,
documentation and synthetic validation receipts. Raw data, model/encoder
weights, private IHGC assets and full installed environments are excluded.
A code reuse license and final paper citation remain to be specified.

The manuscript has not been changed to claim that code is publicly available.
