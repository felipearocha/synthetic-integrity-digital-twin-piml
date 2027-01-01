# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- PINN demo: DeltaK uses physical pressure and size instead of standardized features.
- PINN demo: relative residual and rescaled ln(C); the crack depth no longer stays at its initial value.
- PINN demo: seeded training, and held-out metrics against a constant baseline are printed. Held-out depth still loses to the baseline.
- Script runs without PyTorch; `--no-ml` added.
- Synthetic data: the forced Cl-SCC scenarios raise design temperature together with operating temperature (22 of 100 rows had operating above design, now 0).
- Synthetic data: material grade now belongs to the drawn specification (63 of 100 scenario rows and 57 of 90 piping rows had a pairing such as A106 TP316/316L, now 0). Random draws are unchanged, so PINN metrics are identical.

### Tests
- First test suite (7 tests), run in CI.

### Docs
- docs(license): normalize LICENSE to canonical MIT (strip leading blank line that confused GitHub auto-detection)
- docs: insert real Zenodo DOIs (concept 10.5281/zenodo.20172483, version 10.5281/zenodo.20172484)

### CI
- ci: drop Python 3.10 from matrix (modern scipy/numpy require >=3.11)
## [1.0.1] - 2026-05-13

### Changed
- chore(release): prep v1.0.1 — Zenodo metadata, DOI badge, How to Cite
- chore(meta): add CI matrix, Dependabot, and Integrity Code Series cross-links

[1.0.1]: https://github.com/felipearocha/synthetic-integrity-digital-twin-piml/releases/tag/v1.0.1
## [1.0.0] - 2026-02-18

### Added
- Add files via upload
- Add files via upload

### Other
- Update synthetic_unit_piml_pinn.py
- Update README.md
- Update README.md
- Delete .gitignore
- Delete synthetic-integrity-digital-twin-piml.zip
- Initial commit

[1.0.0]: https://github.com/felipearocha/synthetic-integrity-digital-twin-piml/releases/tag/v1.0.0
