# Changelog

All notable changes to PAQu are recorded here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] – 2026-11-30

First public release, accompanying the PNAS paper ([10.1073/pnas.2614319123](https://doi.org/10.1073/pnas.2614319123)).

### Added
- `PAQu` class: Gibbs sampler with spike-and-slab or Gaussian priors on the condition effects **D**; local false sign rates (`LFSR`); credible intervals; convergence plots (`plot_convergence`).
- Real-data application pipeline for the schizophrenia study (`application/`).
- Fully synthetic simulation study (`simulations/synthetic_simulations.py`).
- Semi-synthetic simulation study built on the real data, comparing PAQu with IsoBayes (followed by edgeR, DESeq2, limma-voom and ALDEx2) and with peptide-level baselines (`simulations/realistic_simulations/`).
- Interactive walkthrough (`vignette.ipynb`).
- `sim` optional dependency (seaborn) for the simulation figures.
- Documentation of the real-data files, tested software versions, and step-by-step instructions for reproducing the paper.

### Changed
- Citation updated from the bioRxiv preprint to the PNAS article.

## Pre-release – 2026-04-16

Code first made public alongside the bioRxiv preprint ([10.64898/2026.04.20.719668](https://doi.org/10.64898/2026.04.20.719668)).
