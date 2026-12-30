# Changelog

## Unreleased

### Changed
- README: AdamW column, what `total_steps` does, both full-step overhead setups, definitions of terms.

### Added
- `scripts/original/`: the recovered training and control scripts, and the raw AdamW results.
- NWL-2.5 evaluation: negative result in `docs/nwl25-results.md`, raw data in `results/nwl25/`.

### Fixed
- The NorMuon-EMA control and the NWL-2.5 evaluation now match the original protocol.
- Removed the NWL-2.5 notebook, which trained a variant based on a misread run label.

## 2.1.0 - 2026-12-30

### Breaking
- The package was renamed from `src` to `nwl`: use `from nwl.nwl2 import NWL2`.
- The v1-v3 code, weights and results moved to `legacy/`.

### Changed
- `nwl2.py` is now the `nwl.nwl2` package and `triton_r6.py` the `nwl.triton_r6` package; public names
  are unchanged.
- README rewritten; the technical report is split into `docs/nwl2-report.md` and `docs/history.md`.
  Figures without raw data in the repository are listed separately.
- CI lints with ruff and also runs the legacy tests and quickstart.

### Added
- `NWL2Config.base_momentum` and `base_beta2`; the defaults reproduce NWL-2.
- NWL-2.5 experiment (training, evaluation, release criterion, notebook). Not concluded yet; no
  NWL-2.5 checkpoint is released.
