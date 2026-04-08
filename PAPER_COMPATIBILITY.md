# Paper Compatibility Guide

This repository preserves the workflow used in the published HELIX paper while also exposing a newer canonical API for ongoing development.

## Which API to use

- Published paper workflow: `from bp_tester import HeteroskedasticityTester`
- Current development API: `from helix import HELIX`

`bp_tester.HeteroskedasticityTester` remains supported as a compatibility alias so paper readers can run the paper-era code path without rewriting examples.

## What stays paper-aligned

- `demo.ipynb` keeps the paper-era import path.
- `research_paper.md` is preserved as the published text and may reflect the paper-era naming and implementation description.
- The notebook's Breusch-Pagan validation example still cross-checks against `statsmodels` on the paper dataset.

## Reproducing the paper workflow

1. Create and activate a fresh Python environment.
2. Install the paper-focused dependency set:

```bash
pip install -r requirements-paper.txt
```

3. Open `demo.ipynb`.
4. Run the notebook top to bottom using the legacy import path already present in the notebook.
5. Generated figures are written into `figures/`.

## Dependency files

- `requirements.txt`: lightweight development/runtime dependencies
- `requirements-paper.txt`: pinned environment intended for paper reproduction and notebook execution

## Notes on naming drift

The codebase now treats `HELIX` as the canonical implementation entrypoint. This does not invalidate the published paper's use of `HeteroskedasticityTester`; it only means the repository supports both names, with the paper-era name retained for reproducibility.

## Notes on validation claims

The strongest validation claim in the paper belongs to the paper's validation example and notebook workflow. Repository documentation outside the paper is intentionally phrased more conservatively so future maintenance changes do not overstate global equivalence claims.
