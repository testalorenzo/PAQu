<p align="center">
  <img src="PAQu.png" alt="PAQu logo" width="220"/>
</p>

<h1 align="center">PAQu — Protein Isoform Abundance Quantification</h1>

<p align="center">
  <a href="https://www.pnas.org/doi/10.1073/pnas.2614319123"><img src="https://img.shields.io/badge/paper-PNAS-red" alt="Paper"/></a>
  <a href="https://testalorenzo.github.io/PAQu_web/"><img src="https://img.shields.io/badge/website-PAQu-blue" alt="Website"/></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-blue" alt="Python 3.8+"/>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License"/>
  <img src="https://img.shields.io/badge/version-1.0.0-orange" alt="Version 1.0.0"/>
</p>

<p align="center"><b>Version 1.0.0</b> · <a href="CHANGELOG.md">Changelog</a></p>

---

## Overview

**PAQu** is a Bayesian method for estimating protein isoform abundances from mass-spectrometry proteomics data. It integrates mass spectrometry and gene expression data to resolve ambiguity when peptide sequences match multiple protein isoforms. The model decomposes observed peptide intensities into isoform-level signals using a Gibbs sampler, while accounting for sample covariates, transcript-level information, and condition effects. PAQu provides uncertainty quantification and a unified multiomics framework for improved accuracy.

It was applied to study protein isoform differences in schizophrenia, revealing elevated C4A levels — but not C4B — in affected individuals versus controls.

For more details, visit the [PAQu website](https://testalorenzo.github.io/PAQu_web/).

### In plain terms

A single gene can produce several slightly different versions of a protein, called *isoforms*, and these versions can do different jobs in our cells. The standard laboratory method for measuring proteins chops them into short fragments (peptides) and measures those. Many fragments are shared by several versions of the same protein, so it is often hard to say which version went up or down. PAQu solves this puzzle statistically: it combines the fragment measurements with RNA data from the same samples, estimates how much of each version is present, and reports how certain each estimate is.

The method is described in:

> Testa L., Klei L., Rengle A., Yocum A., Lewis D.A., Devlin B., Roeder K., MacDonald M.L. (2026). *Estimating protein isoform abundances with PAQu*. PNAS (https://www.pnas.org/doi/10.1073/pnas.2614319123)

---

## How it works

PAQu frames isoform quantification as a constrained matrix factorisation problem:

```
I  =  I₀  +  T × W  +  A × D  +  noise
P  ≈  I × Z  +  noise
```

| Symbol | Meaning | Dimensions | Estimated |
|--------|---------|------------|:---------:|
| **I** | Latent isoform abundances | n samples × q isoforms | ✅ |
| **I₀** | Baseline isoform abundance (intercept) | q isoforms | ✅ |
| **T** | Transcript-level expression covariates | n samples × q isoforms | ❌ |
| **W** | Transcript effect on isoform abundances | q isoforms | ✅ |
| **A** | Binary condition/treatment indicator | n samples | ❌ |
| **D** | Condition effect on isoform abundances | q isoforms | ✅ |
| **P** | Observed peptide intensities | n samples × r peptides | ❌ |
| **Z** | Peptide-to-isoform mapping weights | q isoforms × r peptides | ✅ |

Parameters are inferred via **Gibbs sampling** with conjugate priors. Posterior uncertainty is summarised through the **Local False Sign Rate (LFSR)**.

Optional inputs enrich the model:
- **Xᵢ** — sample-level covariates believed to affect isoform abundances
- **Xₚ** — sample-level covariates believed to affect peptide intensities

---

## Repository structure

| File | Description |
|------|-------------|
| `PAQu/` | Installable package — `PAQu` class (model + Gibbs sampler) |
| `vignette.ipynb` | Interactive walkthrough with pre-rendered figures |
| `CHANGELOG.md` | Version history |
| `CITATION.cff` | Machine-readable citation information |

### `application/`

| File | Description |
|------|-------------|
| `PAQu_application.py` | Real-data analysis pipeline |
| `format_upload.py` | Post-processing helper to format output files |

### `simulations/`

| File | Description |
|------|-------------|
| `synthetic_simulations.py` | Fully synthetic simulation study from the paper |

#### `simulations/realistic_simulations/`

Semi-synthetic simulation study built on the real proteomics data. It uses four of the real-data files (`annotations.csv`, `P_values.csv`, `T_values.csv`, `meta_peptide.csv`; see [Real data](#real-data)), which are expected at the repository root (two levels above this folder). Run the scripts from within this folder.

| File | Description |
|------|-------------|
| `_blocks.py` | Shared helper: loads annotations, builds bipartite blocks and collapsed-isoform dictionaries |
| `_utils.py` | Shared helper: ROC curve utilities |
| `select_subset.py` | One-time step: selects a ~10,000-peptide block-aligned subset of the real dataset |
| `generate_data.py` | Per-replicate data perturbation: samples control subjects, draws ~15 % of isoforms as truly DE, and shifts their peptide intensities by D_size |
| `run_paqu.py` | Fits PAQu on every (seed, D_size) replicate |
| `run_isobayes.py` | Fits IsoBayes per sample on every replicate |
| `run_isobayes_persample.R` | R helper called by `run_isobayes.py`: fits IsoBayes to a single sample |
| `run_de_methods.R` | R helper: applies edgeR, DESeq2 and limma-voom to an IsoBayes-derived counts matrix |
| `run_peptide_baselines.py` | Computes naive peptide-abundance baselines (per-isoform t-test on average / sum / max of mapped peptides) |
| `compare_methods.py` | ROC analysis comparing PAQu, IsoBayes and peptide baselines |
| `compare_methods_combined.py` | Produces the combined 10-vs-10 and 5-vs-5 comparison figures |

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/testalorenzo/PAQu.git
```

Or clone and install in editable mode (recommended if you want to inspect or modify the source):

```bash
git clone https://github.com/testalorenzo/PAQu.git
cd PAQu
pip install -e .
```

Core dependencies (`numpy`, `scipy`, `tqdm`) are installed automatically. Optional extras:

```bash
pip install "PAQu[plot]"        # matplotlib — for plot_convergence() and the vignette
pip install "PAQu[app]"         # pandas, networkx, joblib — for the application scripts
pip install "PAQu[sim]"         # seaborn — for the simulation comparison figures
pip install "PAQu[plot,app,sim]"  # everything
```

### Software and tested versions

`pyproject.toml` declares minimum versions, but those lower bounds have not been tested. The analyses in the paper were run with the versions below.

| Python package | Declared minimum | Tested with |
|---|---|---|
| Python | ≥ 3.8 | 3.12.5 |
| numpy | ≥ 1.20 | 1.26.4 |
| scipy | ≥ 1.7 | 1.13.1 |
| tqdm | ≥ 4.0 | 4.66.5 |
| pandas (`app`) | ≥ 1.2 | 2.2.2 |
| networkx (`app`) | ≥ 2.5 | 3.3 |
| joblib (`app`) | ≥ 1.0 | 1.4.2 |
| matplotlib (`plot`) | ≥ 3.3 | 3.11.0 |
| seaborn (`sim`) | ≥ 0.13 | 0.13.2 |

The comparison methods in `simulations/realistic_simulations/` run in R. They were tested with **R 4.5.2** and **Bioconductor 3.22**:

| R package | Tested with | Used for |
|---|---|---|
| IsoBayes | 1.8.0 | Competing isoform-quantification method |
| edgeR | 4.8.2 | Differential-abundance test on IsoBayes output |
| DESeq2 | 1.50.2 | Differential-abundance test on IsoBayes output |
| limma | 3.66.0 | Differential-abundance test (limma-voom) on IsoBayes output |
| ALDEx2 | 1.42.0 | Differential-abundance test on IsoBayes output |

```r
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(version = "3.22")
BiocManager::install(c("IsoBayes", "edgeR", "DESeq2", "limma", "ALDEx2"))
```

---

## Quick start

For a full walkthrough with figures, see [`vignette.ipynb`](vignette.ipynb).

```python
import numpy as np
from PAQu import PAQu

# Minimal inputs
n, q, r = 50, 3, 10           # samples, isoforms, peptides
P = np.random.randn(n, r)     # observed peptide intensities
M = np.ones((q, r))           # peptide-isoform mask (1 = compatible)
A = np.array([0]*25 + [1]*25) # condition label (0/1)

model = PAQu(A=A, M=M, P=P, T=q)   # T=q → isoform count (no transcript data)
model.fit(n_iter=2000, prior_D='Spike-and-Slab')

# Posterior summaries
I_hat             = model.I_storer[1000:].mean(axis=0)        # isoform abundances
D_hat             = model.D_storer[1000:].mean(axis=0)        # condition effects
lfsr_D            = model.LFSR('D_storer', burn_in=1000)      # local false sign rates
ci_lo, ci_hi      = model.credible_interval('D_storer', 1000) # 95% credible intervals

# Convergence diagnostics
fig = model.plot_convergence(burn_in=1000)
```

---

## Reproducing the results in the paper

All scripts write their results as CSV files in the folder they are run from.

**1. Fully synthetic simulations.** These need no external data.

```bash
pip install -e ".[plot,app,sim]"
python simulations/synthetic_simulations.py
```

**2. Semi-synthetic simulations on real data.** Place the real-data files at the repository root (see [Real data](#real-data)), install the R packages above, then run, in order, from `simulations/realistic_simulations/`:

```bash
cd simulations/realistic_simulations
python select_subset.py          # once: pick a ~10,000-peptide subset (writes real_sim_data/)
python generate_data.py          # create perturbed replicates with known true effects
python run_paqu.py               # fit PAQu to every replicate
python run_isobayes.py --exp     # fit IsoBayes (calls run_isobayes_persample.R and run_de_methods.R)
python run_peptide_baselines.py  # naive peptide-level t-test baselines
python compare_methods.py        # ROC comparison of all methods
python compare_methods_combined.py  # combined figure
```

Each script sets `GROUP_SIZE` near the top: `10` reproduces the 10-vs-10 study and `5` the 5-vs-5 study. Use the same value in every script. Seeds and effect sizes (`SEEDS`, `D_SIZES`) are also set there.

**3. Schizophrenia application.** Place all six real-data files at the repository root and run from there:

```bash
python application/PAQu_application.py
python application/format_upload.py   # formats the results tables
```

---

## Real data

The application and the semi-synthetic simulations use postmortem brain data from **103 subjects (53 with schizophrenia, 50 controls)**. Every sample-level file uses the same subject ID, `HU.ID` (for example `HU10020`). These processed files are **not included in this repository**; they are derived from the public proteomics data and the controlled-access RNA-seq data listed under [Data availability](#data-availability).

| File | Contents | Shape |
|---|---|---|
| `annotations.csv` | Peptide-to-isoform map | 143,743 rows (peptide–transcript pairs) |
| `P_values.csv` | Peptide intensities | 103 subjects × 86,059 peptides |
| `T_values.csv` | Transcript expression | 103 subjects × 53,918 transcripts |
| `meta_peptide.csv` | Proteomics covariates | 103 rows |
| `meta_transcript.csv` | RNA-seq covariates | 103 rows |
| `transcripts-with-significant-tQTL-2024-08-20.txt` | Optional transcript list | 2,165 transcripts |

**`annotations.csv`**: one row per peptide–transcript pair, covering 79,040 unique peptides, 9,169 transcripts (isoforms) and 7,614 genes.

| Column | Meaning |
|---|---|
| `PEPTIDE.SEQUENCE` | Peptide as `[prev].SEQUENCE.[next]`; flanking residues in brackets, `-` marks the protein end; lowercase letters are modified residues |
| `PHOSPHO.SEQUENCES` | Phosphorylated forms, separated by `;` (blank for most rows) |
| `ISOFORMS` | Ensembl protein ID (ENSP) |
| `TRANSCRIPTS` | Matching Ensembl transcript ID (ENST); **the isoform key PAQu uses** |
| `nTRANSCRIPTS` | Number of transcripts the peptide maps to (1–19) |
| `PROTEINS` | UniProt and/or ENSP accessions, separated by `;` |
| `GENES` | Gene symbols, separated by `;` |
| `nGENES` | Number of genes the peptide maps to (1–5) |

**`P_values.csv`**: rows are `HU.ID`, columns are `PEPTIDE.SEQUENCE` strings, values are log2 intensities with no missing values. The 7,019 peptides not listed in `annotations.csv` are ignored.

**`T_values.csv`**: rows are `HU.ID`, columns are ENST IDs, values are log2 expression with no missing values. Only the 9,169 annotated transcripts are used.

**`meta_peptide.csv`**: peptide-level covariates (**Xₚ**) and the condition indicator (**A**).

| Column | Meaning |
|---|---|
| `HU.ID` | Subject ID |
| `DX` | Diagnosis, `Sz` or `C`; becomes the 0/1 condition **A** |
| `PLEX` | TMT plex (batch), `P1`–`P8`; one-hot encoded |
| `AGE` | Age in years |
| `PMI` | Postmortem interval in hours |

**`meta_transcript.csv`**: isoform-level covariates (**Xᵢ**).

| Column | Meaning |
|---|---|
| `HU.ID` | Subject ID |
| `DX` | Diagnosis, `SCZ` or `Control` |
| `SEX` | Sex, coded 0/1 |
| `RIN` | RNA integrity number |
| `INTRONIC`, `INTRAGENIC`, `INTERGENIC`, `rRNA` | RNA-seq read-mapping percentages |
| `INSTITUTION` | Constant (`Pitt`); dropped by the code |
| `AOD` | Age at death, whole years |

**`transcripts-with-significant-tQTL-2024-08-20.txt`**: one column, `transcripts`, listing ENST IDs. Used only when `only_tQTL=True`, which is off in the released configuration.

### Data availability

This is the paper's Data, Materials, and Software Availability statement, with links.

- **Proteomics data:** the mass-spectrometry data are in ProteomeXchange/PRIDE under accession [PXD067633](https://www.ebi.ac.uk/pride/archive/projects/PXD067633/public). Brain samples came from the University of Pittsburgh brain bank.
- **Transcript (RNA-seq) data:** produced by the CommonMind Consortium and available through the NIMH Data Archive, NDA Collection C5032 ([10.15154/nqnz-d106](https://doi.org/10.15154/nqnz-d106)). Access is controlled and requires an NDA data access request. The analyses used the release on Synapse (syn29442530), accessed February 4, 2025.
- **Code:** this repository, release v1.0.0.

The processed input files described above are derived from these sources as described in the paper's Methods and SI Appendix, section 4.

---

## Authors and contributions

Author roles, from the paper's author contributions statement, in the [CRediT taxonomy](https://credit.niso.org/):

| Author | Roles |
|---|---|
| Lorenzo Testa | Conceptualization, Methodology, Investigation, Software, Formal analysis, Writing |
| Lambertus Klei | Conceptualization, Investigation, Formal analysis, Writing |
| Alesia Rengle | Investigation, Formal analysis, Writing |
| Anastasia K. Yocum | Investigation, Resources, Formal analysis |
| David A. Lewis | Resources |
| Bernie Devlin | Conceptualization, Methodology, Investigation, Writing |
| Kathryn Roeder | Conceptualization, Methodology, Investigation, Software, Writing |
| Matthew L. MacDonald | Conceptualization, Methodology, Investigation, Resources, Writing |

Questions and bug reports are welcome through [GitHub issues](https://github.com/testalorenzo/PAQu/issues).

---

## Citation

If you use PAQu in your research, please cite:

```bibtex
@article{testa2026paqu,
  title   = {Estimating protein isoform abundances with {PAQu}},
  author  = {Testa, Lorenzo and Klei, Lambertus and Rengle, Alesia
             and Yocum, Anastasia and Lewis, David A. and Devlin, Bernie
             and Roeder, Kathryn and MacDonald, Matthew L.},
  journal = {Proceedings of the National Academy of Sciences},
  volume  = {123},
  number  = {38},
  pages   = {e2614319123},
  year    = {2026},
  doi     = {10.1073/pnas.2614319123},
  url     = {https://www.pnas.org/doi/10.1073/pnas.2614319123}
}
```

---

## License

This project is released under the [MIT License](LICENSE).