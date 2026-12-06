# Pan-Autoimmune Immunofibrosis State Space & Applicability Boundaries

Reproducible analysis code, audited outputs, figures, and preprint manuscript for:

**Organ Turnover, Mechanism-Specific Trajectory Dissociation, and Identifiability Boundaries of a Disease-Agnostic Immunofibrosis State Space Across Five Human Autoimmune Diseases**

- **Author:** Reiji Yoshikai (Independent Researcher, Japan)
- **ORCID:** https://orcid.org/0009-0005-9097-5454
- **Correspondence:** sukuyoshi.256@gmail.com
- **Repository:** https://github.com/sukuyoshi/PanAutoimmune
- **Prior pSS Salivary Gland Benchmark:** https://www.preprints.org/manuscript/202612.0230/v1

## Overview

Applying the exact a priori locked transcriptional state modules from our prior pSS salivary gland study without modifying a single gene, this repository evaluates longitudinal target-tissue biopsy dynamics across nine independent human cohorts spanning five immune-mediated diseases (pSS, RA, SSc, Psoriasis, IBD [UC/CD]), four organs (salivary gland, joint synovium, skin, intestinal mucosa), and six pharmacologic mechanisms (anti-CD20, anti-IL-6R, methotrexate, pan-anti-TGF-beta, anti-TNF-alpha, anti-alpha4beta7 integrin). It includes primary two-color dye-orientation verification for `GSE32413`, exploratory ELS sub-circuit decomposition (migration, adhesion, survival/LTbetaR, *FAP*), symmetrical healthy-control and stromal-composition audits in IBD and psoriasis, global 96-test BH-FDR adjustment, deduplicated one-patient-one-trajectory PCA, and strictly nested LOPOCV across two-, four-, and five-timepoint longitudinal cohorts.

## Repository Layout

- `manuscript/Preprint_Paper2_PanAutoimmune_Full.md`: Full English preprint manuscript (Markdown)
- `manuscript/Preprint_Paper2_PanAutoimmune.tex`: LaTeX source (LuaLaTeX)
- `manuscript/Preprint_Paper2_PanAutoimmune.pdf`: Compiled preprint PDF
- `data/paper1_benchmarks/`: Bundled pSS TRACTISS (`E-MTAB-15225`) and `E-MEXP-1883` benchmark JSON summaries for standalone reproduction
- `scripts/01_fetch_and_audit_cohorts.py`: Downloads and audits `GSE24742`, `GSE32413`, `GSE55036`, and `E-MTAB-11611` SDRF metadata
- `scripts/02_cross_organ_rituximab_replication.py`: Orientation-corrected cross-organ anti-CD20 replication (`GSE24742`, `GSE32413` with 89/89 dye audit) and anti-TGF-beta comparator (`GSE55036`) + Oldham test + ELS sub-circuit decomposition + `Figure1`
- `scripts/03_disease_agnostic_state_space.py`: Unified state-space geometry, 10,000-permutation cosine alignment (with paired-patient synchronization), same-organ RA RTX vs TCZ dissociation, deduplicated PCA, and strictly nested 2-TP vs 4-TP LOPOCV + `Figure2`
- `scripts/04_fetch_and_audit_expansion_cohorts.py`: Downloads and audits `GSE45867`, `GSE16879`, `GSE73661`, `GSE11903`, and `GSE127797`
- `scripts/05_pan_organ_applicability_and_boundaries.py`: Five-disease pan-organ applicability atlas, global 96-test BH-FDR, RA 3-drug comparison, IBD healthy-control & stromal-composition audit, psoriasis non-lesional control, and strictly nested 5-TP LOPOCV + `Figure3`
- `results/`: Audited JSON summaries and patient-level trajectory CSV tables
- `figures/`: Publication-resolution figures (`Figure1`–`Figure3`)

## Requirements & Reproduction

Tested with Python 3.11+ (`numpy`, `scipy`, `scikit-learn`, `matplotlib`).

```bash
python scripts/01_fetch_and_audit_cohorts.py
python scripts/02_cross_organ_rituximab_replication.py
python scripts/03_disease_agnostic_state_space.py
python scripts/04_fetch_and_audit_expansion_cohorts.py
python scripts/05_pan_organ_applicability_and_boundaries.py
```

## AI-Assisted Technologies Disclosure

Google Gemini was used to assist with Python code implementation, analytical scripting, LaTeX typesetting, and English language editing. The author directed all study design and analytical choices, verified all numerical outputs against primary source data, and assumes full responsibility for the scientific integrity of the work.
