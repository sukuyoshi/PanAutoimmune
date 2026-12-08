# Organ Turnover, Mechanism-Specific Trajectory Dissociation, and Identifiability Boundaries of Locked Immunofibrosis Modules Across Five Human Autoimmune Diseases

**Author:** Reiji Yoshikai (Independent Researcher, Japan)  
**Correspondence:** sukuyoshi.256@gmail.com | **ORCID:** https://orcid.org/0009-0005-9097-5454  
**Subject Area:** Immunology / Systems Biology | **Article Type:** Secondary Longitudinal Analysis

---

## Abstract

**Background:** Chronic immune-mediated inflammatory diseases across distinct organs share B-cell, ectopic lymphoid structure (ELS) immunofibroblast, type I interferon (IFN), and extracellular matrix (ECM) programs, yet clinical responses diverge by organ and mechanism. Whether a priori locked primary Sjogren's disease (pSS) modules generalize across diseases---and where bulk transcriptomic inference fails---remains unmapped.

**Methods:** Applying six locked pSS modules without modifying a single gene, we analyzed nine public longitudinal target-tissue biopsy cohorts across five diseases (pSS, rheumatoid arthritis [RA], systemic sclerosis [SSc], psoriasis, and inflammatory bowel disease [IBD]), four organs, and six drug classes. Audits comprised two-color orientation verification across all 89 `GSE32413` samples, 10,000-iteration permutation tests, 96-test global Benjamini-Hochberg false discovery rate (BH-FDR) control, exploratory ELS sub-circuit decomposition, tissue-composition controls, Oldham's regression-to-the-mean test, deduplicated PCA, and strictly nested leave-one-patient-out cross-validation (LOPOCV).

**Results:** Anti-CD20 trajectories aligned across pSS salivary gland and RA synovium (cos_3 = +0.992, p = 0.0092), whereas within RA synovium tocilizumab suppressed `Immunofibroblast_ELS_niche` (Delta Z = -0.985, q = 0.0234) versus rituximab (-0.179; MWU p = 0.0100). In orientation-corrected SSc skin, rituximab (-0.578, q = 0.0208) and fresolimumab (-0.516, p = 0.0488) aligned globally (cos_6 = +0.888) yet separated across ELS sub-circuits (survival/LTbetaR vs *VCAM1*/*CCL19*). `Fibrosis_ECM_pure` did not reverse in low-turnover organs (pSS, RA, SSc; all p >= 0.135) despite ELS suppression, whereas IBD responders reduced bulk ECM toward healthy controls (q = 0.0208-0.0390) alongside pan-fibroblast stromal contraction (ratio p = 0.413-0.945). Psoriasis responder ECM rose (+0.856, p = 0.0186) toward non-lesional skin via epidermal dilution. Nested LOPOCV (lambda = 2.0) failed on two-timepoint cohorts (3/5 canonical R^2 < 0) but generalized on four-timepoint SSc (R^2 = +0.118) and five-timepoint psoriasis (R^2 = +0.380).

**Conclusions:** Locked immunofibrosis modules separate therapeutic mechanisms and organ-turnover regimes across five diseases while defining explicit compositional and sampling boundaries where single-cell, spatial, or perturbation studies are required.

---

## 1. Introduction

Organ-based clinical classification divides chronic immune-mediated inflammatory diseases---including primary Sjogren's disease (pSS), rheumatoid arthritis (RA), systemic sclerosis (SSc), psoriasis, and inflammatory bowel disease (IBD)---into separate specialties. At the target-tissue level, however, these conditions share recurring cellular programs: CD20+ B-cell infiltrates, long-lived plasma-cell niches, ectopic lymphoid structure (ELS) immunofibroblasts (*PDPN*, *FAP*, *CXCL13*, *CCL19*, *CCL21*, *TNFSF13B*/BAFF, *ICAM1*, *VCAM1*, *IL7*, *LTBR*), type I interferon (IFN) signaling, tissue damage/apoptosis, and extracellular matrix (ECM) remodeling [1-4].

In a preceding longitudinal analysis of human pSS salivary gland biopsies (`E-MEXP-1883` and TRACTISS `E-MTAB-15225`) [5], we locked six mechanistic transcriptional modules and observed three longitudinal regimes under anti-CD20 therapy (rituximab): a two-course threshold for tissue CD20+ B-cell depletion, persistent long-lived plasma-cell and type I IFN modules, and established ECM fibrosis programs resisting cohort-wide reversal. Here we apply these exact six locked modules, unaltered by a single gene, across nine public longitudinal human biopsy cohorts spanning five diseases, four organs, and six drug classes [5-12], paired with exploratory ELS sub-circuit decomposition, symmetrical bulk-composition audits in psoriasis and IBD, and strictly nested LOPOCV.

---

## 2. Results

### 2.1 Primary Metadata, Platform Scale, and Two-Color Channel-Orientation Audit

1. **Two-Color Ratio Inversion Audit in `GSE32413`:** Channel metadata across all 89 samples (`GPL4133`) established `VALUE = log2(UHR/Biopsy)`, yielding inverted skin keratins (*KRT10*, *KRT14* < 0) and positive *ALB* (> 0) in 89/89 samples. Negation to `log2(Biopsy/UHR)` restored positive *KRT10*/*KRT14* (89/89), negative *ALB* (89/89), and expected SSc elevations (*SFRP4* +3.831, *COMP* +1.410, *THBS1* +1.538, *COL1A1* +0.644). All six remaining GEO cohorts were single-channel Affymetrix arrays with positive orientation.
2. **Cohort Verification and Exclusions:** `GSE55036` (`GPL571`, 53 samples) confirmed serial fresolimumab biopsies (W0, W3/4 n=14, W7 n=14, W24 n=10) [8]. `GSE127797` (lupus nephritis, 88 samples) lacked paired longitudinal timestamps and was excluded. `E-MTAB-11611` (R4RA) [13] SDRF audit confirmed that processed counts and randomized treatment-arm labels are not publicly deposited.
3. **Scale & Coverage:** Linear matrices were `log2(max(x,0)+1)` transformed; pre-logged matrices were not double-logged. Paired median shift checks showed zero drift (`GSE24742` p=0.1294, `GSE32413` p=0.3125, `GSE55036` p=0.9515). Locked-module gene coverage was 44/44 on `GPL570`, `GPL4133`, `GPL6244`, and 43/44 on `GPL571` (missing *TNFSF13B*).

### 2.2 Cross-Organ Anti-CD20 Replication, SSc ELS Suppression, and Persistent Structural Collagen

- **RA Synovium (`GSE24742`, W0->W12, n=12):** `CD20_Bcell_target` trended downward (Delta Z = -0.267, p = 0.0640; *MS4A1* -0.835, p = 0.0049, 10/12 down); `Plasma_cell_longlived` (-0.282, p = 0.1099), `IFN_core` (-0.163, p = 0.1099), `Immunofibroblast_ELS_niche` (-0.179, p = 0.4238), and `Fibrosis_ECM_pure` (-0.047, p = 0.6221) did not decrease significantly.
- **SSc Forearm Skin (`GSE32413`, BASE->6M, n=10):** `CD20_Bcell_target` was unchanged (+0.022, p = 0.4316), whereas `Immunofibroblast_ELS_niche` declined in 10/10 patients (-0.578, p = 0.00195, global q = 0.0208; array-median -0.586, p = 0.00195; array-Z -0.451, p = 0.00391; common-9 -0.474, p = 0.00391) while remaining above healthy skin (-1.634, p = 0.00026). `Fibrosis_ECM_pure` did not reverse significantly (-0.239, p = 0.1602; *COL1A1* p = 0.232, *COL1A2* p = 0.432, *COL3A1* p = 0.232).
- **SSc Fresolimumab (`GSE55036`):** W7 target engagement was confirmed (*THBS1* -0.372, p = 0.0107; *SERPINE1* -0.610, p = 0.0353; *FN1* -0.450, p = 0.0134). W24 `Immunofibroblast_ELS_niche` showed nominal reduction (-0.516, p = 0.0488, global q = 0.156), while `Fibrosis_ECM_pure` remained non-significant (W7 -0.182, p = 0.1353; W24 -0.241, p = 0.4922). Apparent baseline-change correlation (rho = -0.640, p = 0.0138) collapsed under Oldham's test (rho = -0.139, p = 0.6369) [14].

### 2.3 Cross-Organ Geometry, Exploratory ELS Sub-Circuits, and Deduplicated PCA

- **Alignment & RA Mechanism Dissociation:** `pSS_RTX_W48` and `RA_RTX_W12` aligned on canonical axes (cos_3 = +0.992, p = 0.0092; cos_6 = +0.770). Within RA synovium (`GPL570`, W12), tocilizumab (`GSE45867`, n=12) reduced `Immunofibroblast_ELS_niche` (-0.985, q = 0.0234) versus rituximab (-0.179; MWU p = 0.0100, Cliff's delta = +0.611), while `Fibrosis_ECM_pure` was indistinguishable (p = 0.671). SSc rituximab and fresolimumab converged in 6D direction (cos_6 = +0.888, p = 0.0209).
- **Exploratory ELS Sub-Circuits:** SSc rituximab reduced survival/LTbetaR (-1.243, p = 0.00195; *TNFSF13B* p = 0.00391, *LTBR* p = 0.00586) and *VCAM1* (p = 0.0137) without shifting migration (-0.237, p = 0.322) or *FAP* (-0.123, p = 0.846). SSc fresolimumab W24 lowered *VCAM1* (p = 0.00195) and *CCL19* (p = 0.0195) with flat available survival/LTbetaR (-0.159, p = 0.846). RA tocilizumab suppressed migration (-0.959, p = 0.00244), adhesion (-1.571, p = 0.00098), and survival/LTbetaR (-0.846, p = 0.0161) while sparing *FAP* (+0.276, p = 0.339).
- **Deduplicated PCA & Falsification:** Unique-patient PCA (n=45, n=41) recovered PC2 (21.0%-22.4% variance) separating B-cell/plasma shifts from ECM fibrosis. Baseline index `S_Immune_vs_Scar` showed an exploratory trend in RA rituximab (AUROC = 0.889, p = 0.0636) but no stratification in RA tocilizumab (p = 0.265), IBD infliximab (p >= 0.479), or UC vedolizumab (p = 0.579).

### 2.4 Pan-Organ Applicability Atlas and Compositional Controls

- **IBD Mucosa (`GSE16879`, `GSE73661`):** Unstratified infliximab cohorts showed nominal ECM declines across UC colon (-0.367, p = 0.0395), CD colon (-0.466, p = 0.0182), and CD ileum (-0.361, p = 0.0182). CD colon responders (n=11) achieved global-FDR reductions in `Fibrosis_ECM_pure` (-0.745, q = 0.0208) versus non-responders (-0.029, p = 0.938). UC vedolizumab was flat on ECM at W6 (-0.042, p = 0.714) but reduced ECM in W52 healed mucosa (-1.052, q = 0.0390; non-healed +0.390, p = 0.313). Pan-fibroblast stromal markers declined in parallel (CD colon -0.599, p = 0.00098; UC VDZ W52 -0.939, p = 0.00464), leaving the ECM-minus-stromal log2 ratio unchanged (p = 0.413-0.945).
- **Psoriasis (`GSE11903`):** Etanercept responders converged toward non-lesional skin on `IFN_core` (-2.018, q = 0.0208) and `Plasma_cell_longlived` (-0.844, q = 0.0208), whereas bulk `Fibrosis_ECM_pure` rose (+0.856, p = 0.0186) toward higher non-lesional skin (+0.461 vs lesional W0 +0.161), consistent with epidermal dilution.

### 2.5 Strictly Nested LOPOCV Identifiability

At lambda = 2.0, two-timepoint small-n cohorts (5 arms) failed to generalize reliably (3/5 canonical R^2 < 0; 5/5 IFN R^2 < 0). Pooling four timepoints in the same SSc cohort (`GSE55036`, 37 transitions) achieved positive generalization (canonical R^2 = +0.118, +10.2% vs constant drift). Five-timepoint psoriasis (`GSE11903`, 58 transitions) achieved R^2 = +0.380 (+15.6% vs constant drift, +22.2% vs persistence) on disease-relevant IFN/ELS/ECM axes, but remained negative (-0.079) on non-dominant canonical B-cell axes.

---

## 3. Discussion & Limitations

1. **Observational bulk correlations do not prove causal cell-cell interactions**, and open-label cohorts (`GSE24742`, `GSE32413`, `GSE45867`, `GSE55036`) lack concurrent placebo arms.
2. **Bulk compositional confounding** (psoriasis epidermal dilution and IBD pan-stromal contraction) requires paired single-cell RNA-seq, spatial transcriptomics, and perturbation experiments to isolate cell-intrinsic mechanisms.
3. **Cross-trial contrasts and missing probes** (*TNFSF13B* absent on `GPL571`) remain observational rather than within-trial randomized comparisons.
4. **Dynamical operator identifiability** requires both denser longitudinal sampling (>= 4-5 timepoints) and biologically active state axes.

---

## 4. Methods

Primary modules, preprocessing, two-color orientation correction, baseline Z-standardization, exact non-parametric hypothesis tests, global 96-test BH-FDR, 10,000-iteration permutation tests, Oldham's test, deduplicated PCA, and strictly nested LOPOCV are fully implemented in `scripts/01` through `scripts/05` at https://github.com/sukuyoshi/PanAutoimmune.

**Use of Artificial Intelligence Tools:** Google Gemini was used to assist with Python code implementation, analytical scripting, LaTeX typesetting, and English language editing. The author directed all study design and analytical choices, verified all numerical outputs against primary source matrices and JSON summaries, and assumes full responsibility for the scientific integrity of the manuscript.

---

## Declarations

- **Ethics Statement:** Only de-identified, publicly deposited human datasets were analyzed; no new ethical approval or informed consent was required.
- **Data and Code Availability:** Publicly available at NCBI GEO, BioStudies/ArrayExpress, and https://github.com/sukuyoshi/PanAutoimmune (MIT license).
- **Competing Interests and Funding:** None declared; no external funding received.
- **Artificial Intelligence Disclosure:** Detailed in the Methods section above.
