import csv
import gzip
import json
import math
import os
import re
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")


def resolve_pss_results_dir():
    local_dir = os.path.join(DATA_DIR, "paper1_benchmarks")
    if os.path.exists(os.path.join(local_dir, "tractiss_emtab15225_validation.json")):
        return local_dir
    return os.path.join(os.path.dirname(BASE_DIR), "pss_longitudinal_validation", "public_release_package", "results")


MODULES = {
    "P_parenchyma": ["AQP5", "AQP3", "MUC5B", "MUC7", "LTF", "LYZ", "PIP", "AMY1A", "CLDN1", "CDH1", "EPCAM"],
    "D_damage_fibrosis": ["COL1A1", "COL3A1", "FN1", "TGFB1", "MMP9", "CASP3", "BAX", "VIM", "ACTA2", "TIMP1"],
    "I_cyt_effector": ["IFI44L", "MX1", "ISG15", "IFIT1", "CXCL10", "TNFSF13B", "CD19", "CD38", "GZMB", "STAT1"],
    "I_reg_tolerance": ["FOXP3", "IL2RA", "CTLA4", "IL10", "TGFBR2", "IKZF2", "TIGIT", "LAG3", "TNFRSF18", "ENTPD1"],
    "IFN_core": ["IFI44L", "MX1", "ISG15", "IFIT1", "IFIT3", "OAS1", "RSAD2", "IFI6"],
    "CD20_Bcell_target": ["MS4A1", "CD19", "CD79A", "CD79B", "BLK", "CD22"],
    "Plasma_cell_longlived": ["SDC1", "MZB1", "PRDM1", "XBP1", "JCHAIN", "TNFRSF17", "IGKC"],
    "Immunofibroblast_ELS_niche": ["PDPN", "FAP", "CXCL13", "CCL19", "CCL21", "TNFSF13B", "ICAM1", "VCAM1", "IL7", "LTBR"],
    "Fibrosis_ECM_pure": ["COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "TIMP1", "LOX", "POSTN", "TGFB1"],
    "Myofibroblast_Scar": ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "LOX", "LOXL2", "POSTN", "FN1"],
    "Apoptosis_Damage_pure": ["CASP3", "BAX", "MMP9", "VIM"],
}

CORE_SIX = [
    "CD20_Bcell_target",
    "Plasma_cell_longlived",
    "IFN_core",
    "Immunofibroblast_ELS_niche",
    "Apoptosis_Damage_pure",
    "Fibrosis_ECM_pure",
]

ELS_SUBCIRCUITS = {
    "ELS_Migration": ["CXCL13", "CCL19", "CCL21"],
    "ELS_Adhesion_Stroma": ["PDPN", "ICAM1", "VCAM1"],
    "ELS_Survival_LT": ["TNFSF13B", "IL7", "LTBR"],
    "ELS_FAP_only": ["FAP"],
}

ELS_COMMON9 = [g for g in MODULES["Immunofibroblast_ELS_niche"] if g != "TNFSF13B"]


def bh_fdr(pvals):
    p = np.asarray([1.0 if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x) for x in pvals], dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / float(i + 1)
        prev = min(prev, val)
        q[i] = min(prev, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return [round(float(x), 5) for x in out]


def extract_clean_symbol(raw_val):
    s = str(raw_val).strip()
    if not s or s in ("---", "NA", "null", "None"):
        return ""
    parts = [p.strip() for p in re.split(r"///|//|;|,", s) if p.strip() and p.strip() != "---"]
    uniq = sorted(set(p.upper() for p in parts))
    if len(uniq) == 1:
        cand = uniq[0]
        if re.match(r"^[A-Z0-9][A-Z0-9._-]{1,20}$", cand):
            return cand
    return ""


def load_gpl_map(gpl_id):
    annot_gz = os.path.join(DATA_DIR, f"{gpl_id}.annot.gz")
    probe_to_sym = {}
    in_table = False
    header = []
    sym_col = -1
    id_col = 0
    with gzip.open(annot_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.rstrip("\r\n")
            if ls.startswith("!platform_table_begin"):
                in_table = True
                header = []
                continue
            if ls.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = ls.split("\t")
            if not header:
                header = parts
                low = [h.strip().lower() for h in header]
                for cand in ("gene symbol", "gene_symbol", "symbol", "hgnc_symbol", "orf"):
                    if cand in low:
                        sym_col = low.index(cand)
                        break
                if "id" in low:
                    id_col = low.index("id")
                continue
            if sym_col < 0 or len(parts) <= max(id_col, sym_col):
                continue
            pid = parts[id_col].strip()
            sym = extract_clean_symbol(parts[sym_col])
            if pid and sym:
                probe_to_sym[pid] = sym
    return probe_to_sym


def load_geo_gene_matrix(gse_id, apply_log2=True, negate_values=False, extra_genes=None, return_array_stats=False):
    gz_path = os.path.join(DATA_DIR, f"{gse_id}_series_matrix.txt.gz")
    accessions, titles, sources, platforms, char_rows = [], [], [], [], []
    ch1_labels, ch2_labels = [], []
    probes, vals = [], []
    in_table = False
    table_header = []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.rstrip("\r\n")
            if ls.startswith("!Sample_geo_accession"):
                accessions = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_title"):
                titles = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_source_name_ch1"):
                sources = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_platform_id"):
                platforms = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_label_ch1"):
                ch1_labels = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_label_ch2"):
                ch2_labels = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in ls.split("\t")[1:]])
            elif ls.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif ls.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                parts = ls.split("\t")
                if not table_header:
                    table_header = [x.strip('"') for x in parts]
                else:
                    probes.append(parts[0].strip('"'))
                    row_v = []
                    for v in parts[1:]:
                        vs = v.strip('"').strip()
                        try:
                            row_v.append(float(vs))
                        except ValueError:
                            row_v.append(np.nan)
                    vals.append(row_v)

    mat = np.array(vals, dtype=float)
    if apply_log2:
        mat = np.log2(np.maximum(mat, 0.0) + 1.0)
    if negate_values:
        mat = -mat

    array_medians = np.nanmedian(mat, axis=0)
    array_sds = np.nanstd(mat, axis=0, ddof=1)

    gpl_id = platforms[0]
    pmap = load_gpl_map(gpl_id)
    target_genes = set(g for gl in MODULES.values() for g in gl)
    if extra_genes:
        target_genes.update(extra_genes)
    sym_to_rows = {}
    for idx, pid in enumerate(probes):
        sym = pmap.get(pid)
        if sym and sym in target_genes:
            sym_to_rows.setdefault(sym, []).append(idx)

    gene_expr = {}
    for sym, idxs in sym_to_rows.items():
        sub = mat[idxs, :]
        gene_expr[sym] = np.nanmedian(sub, axis=0)

    samples = []
    for i, gsm in enumerate(accessions):
        samples.append({
            "idx": i,
            "gsm": gsm,
            "title": titles[i] if i < len(titles) else "",
            "source": sources[i] if i < len(sources) else "",
            "chars": [r[i] for r in char_rows if i < len(r)],
        })
    if return_array_stats:
        arr_meta = {
            "array_medians": array_medians,
            "array_sds": array_sds,
            "ch1_labels": sorted(set(ch1_labels)),
            "ch2_labels": sorted(set(ch2_labels)),
            "gpl_id": gpl_id,
        }
        return samples, gene_expr, arr_meta
    return samples, gene_expr


def compute_module_scores(gene_expr, base_indices, module_dict=None):
    if module_dict is None:
        module_dict = MODULES
    z_gene = {}
    for g, vec in gene_expr.items():
        b = vec[base_indices]
        b_fin = b[np.isfinite(b)]
        mu = float(np.mean(b_fin)) if len(b_fin) else 0.0
        sd = float(np.std(b_fin, ddof=1)) if len(b_fin) > 1 else 1.0
        if not np.isfinite(sd) or sd < 1e-6:
            sd = 1.0
        z_gene[g] = (vec - mu) / sd

    n_s = len(next(iter(gene_expr.values())))
    mod_z = {}
    mod_log2 = {}
    for mname, mgenes in module_dict.items():
        present = [g for g in mgenes if g in gene_expr]
        if not present:
            mod_z[mname] = np.full(n_s, np.nan)
            mod_log2[mname] = np.full(n_s, np.nan)
        else:
            mod_z[mname] = np.nanmean(np.vstack([z_gene[g] for g in present]), axis=0)
            mod_log2[mname] = np.nanmean(np.vstack([gene_expr[g] for g in present]), axis=0)
    return mod_z, mod_log2


def paired_stats(dz_arr, dl_arr):
    dz = np.asarray(dz_arr, dtype=float)
    dl = np.asarray(dl_arr, dtype=float)
    mask = np.isfinite(dz) & np.isfinite(dl)
    dz = dz[mask]
    dl = dl[mask]
    n = len(dz)
    if n < 2:
        return {"n_pairs": int(n)}
    try:
        wp = float(stats.wilcoxon(dz, method="exact").pvalue)
    except Exception:
        wp = float("nan")
    try:
        tp = float(stats.ttest_1samp(dz, 0.0).pvalue)
    except Exception:
        tp = float("nan")
    try:
        wp_l = float(stats.wilcoxon(dl, method="exact").pvalue)
    except Exception:
        wp_l = float("nan")
    return {
        "n_pairs": int(n),
        "mean_dz": round(float(np.mean(dz)), 4),
        "median_dz": round(float(np.median(dz)), 4),
        "sd_dz": round(float(np.std(dz, ddof=1)), 4),
        "wilcoxon_p_z": None if math.isnan(wp) else round(wp, 5),
        "paired_t_p_z": None if math.isnan(tp) else round(tp, 5),
        "mean_dlog2": round(float(np.mean(dl)), 4),
        "median_dlog2": round(float(np.median(dl)), 4),
        "wilcoxon_p_log2": None if math.isnan(wp_l) else round(wp_l, 5),
        "n_neg": int(np.sum(dz < 0)),
        "n_pos": int(np.sum(dz > 0)),
    }


def add_within_arm_fdr(paired_dict):
    pvals = [paired_dict[m].get("wilcoxon_p_z") for m in CORE_SIX]
    qvals = bh_fdr(pvals)
    for m, qv in zip(CORE_SIX, qvals):
        paired_dict[m]["arm_fdr_q"] = qv


def compute_els_subcircuits(gene_expr, base_idx, post_idx, z_base_idx=None):
    sub_dict = dict(ELS_SUBCIRCUITS)
    sub_dict["ELS_common9"] = ELS_COMMON9
    mz, ml = compute_module_scores(gene_expr, base_idx if z_base_idx is None else z_base_idx, module_dict=sub_dict)
    out_sub = {}
    for sname, sgenes in sub_dict.items():
        pres = [g for g in sgenes if g in gene_expr]
        dz = [float(mz[sname][j] - mz[sname][i]) for i, j in zip(base_idx, post_idx)]
        dl = [float(ml[sname][j] - ml[sname][i]) for i, j in zip(base_idx, post_idx)]
        st = paired_stats(dz, dl)
        st["genes_present"] = pres
        out_sub[sname] = st
    out_genes = {}
    for g in MODULES["Immunofibroblast_ELS_niche"]:
        if g in gene_expr:
            dl = [float(gene_expr[g][j] - gene_expr[g][i]) for i, j in zip(base_idx, post_idx)]
            out_genes[g] = {
                "mean_dlog2": round(float(np.mean(dl)), 4),
                "wilcoxon_p": round(float(stats.wilcoxon(dl, method="exact").pvalue), 5),
                "n_neg": int(sum(x < 0 for x in dl)),
                "n_pos": int(sum(x > 0 for x in dl)),
            }
    return {"subcircuits": out_sub, "els_genes": out_genes}


def compute_auroc(pos_vals, neg_vals):
    pos = np.asarray(pos_vals, dtype=float)
    neg = np.asarray(neg_vals, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    res = stats.mannwhitneyu(pos, neg, alternative="two-sided", method="exact")
    auc = float(res.statistic) / float(len(pos) * len(neg))
    return auc, float(res.pvalue)


def analyze_gse24742_ra_rtx(delta_rows):
    samples, gene_expr, arr_meta = load_geo_gene_matrix("GSE24742", apply_log2=True, return_array_stats=True)
    by_pat = {}
    for s in samples:
        m = re.match(r"^(RTX\d+)\s+(T0|T12)$", s["title"].strip())
        if not m:
            continue
        pid, tp = m.group(1), m.group(2)
        resp = ""
        for ch in s["chars"]:
            if ch.lower().startswith("response:"):
                resp = ch.split(":", 1)[1].strip()
        if not resp:
            if "Good-responder" in s["source"]:
                resp = "EULAR Good-responder"
            elif "Moderate-responder" in s["source"]:
                resp = "EULAR Moderate-responder"
            elif "Poor-responder" in s["source"]:
                resp = "EULAR Poor-responder"
        entry = by_pat.setdefault(pid, {"response": ""})
        entry[tp] = s["idx"]
        if resp:
            entry["response"] = resp

    pids = sorted([p for p, d in by_pat.items() if "T0" in d and "T12" in d], key=lambda x: int(x[3:]))
    base_idx = [by_pat[p]["T0"] for p in pids]
    post_idx = [by_pat[p]["T12"] for p in pids]
    mod_z, mod_log2 = compute_module_scores(gene_expr, base_idx)

    dmed = [float(arr_meta["array_medians"][j] - arr_meta["array_medians"][i]) for i, j in zip(base_idx, post_idx)]
    arr_qc = {
        "mean_dmed": round(float(np.mean(dmed)), 4),
        "wilcoxon_p": round(float(stats.wilcoxon(dmed, method="exact").pvalue), 5),
    }

    paired_out = {}
    resp_split_out = {}
    base_pred_out = {}
    for mname in MODULES.keys():
        dz = [float(mod_z[mname][by_pat[p]["T12"]] - mod_z[mname][by_pat[p]["T0"]]) for p in pids]
        dl = [float(mod_log2[mname][by_pat[p]["T12"]] - mod_log2[mname][by_pat[p]["T0"]]) for p in pids]
        paired_out[mname] = paired_stats(dz, dl)

        dz_gm = [dz[i] for i, p in enumerate(pids) if "Poor" not in by_pat[p]["response"]]
        dz_pr = [dz[i] for i, p in enumerate(pids) if "Poor" in by_pat[p]["response"]]
        auc_d, p_d = compute_auroc(dz_gm, dz_pr)
        resp_split_out[mname] = {
            "n_resp_good_mod": len(dz_gm),
            "n_poor": len(dz_pr),
            "mean_dz_good_mod": round(float(np.mean(dz_gm)), 4),
            "mean_dz_poor": round(float(np.mean(dz_pr)), 4),
            "mwu_exact_p": round(p_d, 5),
        }

        b_gm = [float(mod_z[mname][by_pat[p]["T0"]]) for p in pids if "Poor" not in by_pat[p]["response"]]
        b_pr = [float(mod_z[mname][by_pat[p]["T0"]]) for p in pids if "Poor" in by_pat[p]["response"]]
        auc_b, p_b = compute_auroc(b_gm, b_pr)
        base_pred_out[mname] = {
            "mean_base_z_good_mod": round(float(np.mean(b_gm)), 4),
            "mean_base_z_poor": round(float(np.mean(b_pr)), 4),
            "auroc_higher_predicts_resp": round(auc_b, 4),
            "mwu_exact_p": round(p_b, 5),
        }
    add_within_arm_fdr(paired_out)

    for p in pids:
        i0, i1 = by_pat[p]["T0"], by_pat[p]["T12"]
        row = {
            "cohort": "GSE24742_RA_Synovium_RTX_W12",
            "organ": "RA_Synovium",
            "drug": "Rituximab",
            "interval": "W0_to_W12",
            "patient_id": p,
            "subgroup": by_pat[p]["response"],
        }
        for mname in CORE_SIX:
            row[f"{mname}_base_z"] = round(float(mod_z[mname][i0]), 4)
            row[f"{mname}_dz"] = round(float(mod_z[mname][i1] - mod_z[mname][i0]), 4)
            row[f"{mname}_dlog2"] = round(float(mod_log2[mname][i1] - mod_log2[mname][i0]), 4)
        delta_rows.append(row)

    b_ifn = np.array([float(mod_z["IFN_core"][by_pat[p]["T0"]]) for p in pids])
    b_fib = np.array([float(mod_z["Fibrosis_ECM_pure"][by_pat[p]["T0"]]) for p in pids])
    t_fib = np.array([float(mod_z["Fibrosis_ECM_pure"][by_pat[p]["T12"]]) for p in pids])
    d_fib = t_fib - b_fib
    rho_ifn_dfib, p_ifn_dfib = stats.spearmanr(b_ifn, d_fib)
    rho_fib_dfib, p_fib_dfib = stats.spearmanr(b_fib, d_fib)
    rho_old_fib, p_old_fib = stats.spearmanr(0.5 * (b_fib + t_fib), d_fib)

    key_genes = {}
    for g in ("MS4A1", "CD19", "MZB1", "IGKC", "TNFSF13B", "CXCL13", "CCL19", "COL1A1", "LOX", "FN1"):
        if g in gene_expr:
            dl = [float(gene_expr[g][by_pat[p]["T12"]] - gene_expr[g][by_pat[p]["T0"]]) for p in pids]
            key_genes[g] = {
                "mean_dlog2": round(float(np.mean(dl)), 4),
                "wilcoxon_p": round(float(stats.wilcoxon(dl, method="exact").pvalue), 5),
                "n_neg": int(sum(x < 0 for x in dl)),
                "n_pos": int(sum(x > 0 for x in dl)),
            }

    els_sub = compute_els_subcircuits(gene_expr, base_idx, post_idx)

    return {
        "cohort": "GSE24742",
        "disease": "RA",
        "organ": "Synovium",
        "drug": "Rituximab (1 course, W0->W12)",
        "n_paired_patients": len(pids),
        "array_global_shift_qc": arr_qc,
        "response_counts": {k: sum(1 for p in pids if by_pat[p]["response"] == k) for k in sorted(set(by_pat[p]["response"] for p in pids))},
        "paired_W0_to_W12": paired_out,
        "els_subcircuit_decomposition": els_sub,
        "key_gene_dlog2": key_genes,
        "delta_good_mod_vs_poor": resp_split_out,
        "baseline_prediction_good_mod_vs_poor": base_pred_out,
        "fibrosis_correlations": {
            "spearman_base_IFN_vs_dFibrosis": {"rho": round(float(rho_ifn_dfib), 4), "p": round(float(p_ifn_dfib), 5)},
            "spearman_base_Fib_vs_dFibrosis": {"rho": round(float(rho_fib_dfib), 4), "p": round(float(p_fib_dfib), 5)},
            "oldham_mean_Fib_vs_dFibrosis": {"rho": round(float(rho_old_fib), 4), "p": round(float(p_old_fib), 5)},
        },
    }


def analyze_gse32413_ssc_rtx(delta_rows):
    orient_genes = {"KRT10", "KRT14", "ALB", "SFRP4", "COMP", "THBS1"}
    samples, gene_expr, arr_meta = load_geo_gene_matrix(
        "GSE32413",
        apply_log2=False,
        negate_values=True,
        extra_genes=orient_genes,
        return_array_stats=True,
    )

    k10 = gene_expr["KRT10"]
    k14 = gene_expr["KRT14"]
    alb = gene_expr["ALB"]
    n_tot = len(samples)
    assert int(np.sum(k10 > 0)) == n_tot
    assert int(np.sum(k14 > 0)) == n_tot
    assert int(np.sum(alb < 0)) == n_tot

    norm_raw_idx = [s["idx"] for s in samples if s["source"].startswith("NormalRIT_")]
    dssc_raw_idx = [s["idx"] for s in samples if s["source"].startswith("dSSc_")]
    dye_audit = {
        "n_samples_audited": n_tot,
        "ch1_label_biopsy": arr_meta["ch1_labels"],
        "ch2_label_uhr": arr_meta["ch2_labels"],
        "raw_value_definition": "log2(CH2DL_MEAN / CH1DL_MEAN) = log2(UHR / Biopsy)",
        "orientation_correction": "negated to log2(Biopsy / UHR)",
        "corrected_KRT10_pos_count": int(np.sum(k10 > 0)),
        "corrected_KRT14_pos_count": int(np.sum(k14 > 0)),
        "corrected_ALB_neg_count": int(np.sum(alb < 0)),
        "dye_swap_anomalies": 0,
        "corrected_dSSc_minus_Normal_SFRP4": round(float(np.nanmean(gene_expr["SFRP4"][dssc_raw_idx]) - np.nanmean(gene_expr["SFRP4"][norm_raw_idx])), 4),
        "corrected_dSSc_minus_Normal_COMP": round(float(np.nanmean(gene_expr["COMP"][dssc_raw_idx]) - np.nanmean(gene_expr["COMP"][norm_raw_idx])), 4),
        "corrected_dSSc_minus_Normal_THBS1": round(float(np.nanmean(gene_expr["THBS1"][dssc_raw_idx]) - np.nanmean(gene_expr["THBS1"][norm_raw_idx])), 4),
        "corrected_dSSc_minus_Normal_COL1A1": round(float(np.nanmean(gene_expr["COL1A1"][dssc_raw_idx]) - np.nanmean(gene_expr["COL1A1"][norm_raw_idx])), 4),
    }

    grouped = {}
    for s in samples:
        src_head = s["source"].split(",")[0].strip()
        m = re.match(r"^(RIT\d+)_(PREBASE|BASE|6MOS|25MOS|36MOS)_(FA|B)(?:_r)?$", src_head)
        if m:
            pid, tp, site = m.group(1), m.group(2), m.group(3)
            grouped.setdefault((pid, tp, site), []).append(s["idx"])
        elif src_head.startswith("NormalRIT_"):
            m2 = re.match(r"^(NormalRIT_\d+)", src_head)
            if m2:
                grouped.setdefault((m2.group(1), "NORM", "SKIN"), []).append(s["idx"])

    collapsed_keys = sorted(grouped.keys())
    col_gene_expr = {}
    for g, vec in gene_expr.items():
        col_gene_expr[g] = np.array([float(np.nanmean(vec[grouped[k]])) for k in collapsed_keys], dtype=float)
    col_arr_med = np.array([float(np.nanmean(arr_meta["array_medians"][grouped[k]])) for k in collapsed_keys], dtype=float)
    col_arr_sd = np.array([float(np.nanmean(arr_meta["array_sds"][grouped[k]])) for k in collapsed_keys], dtype=float)
    key_to_i = {k: i for i, k in enumerate(collapsed_keys)}

    fa_pids = sorted([p for (p, tp, site) in collapsed_keys if tp == "BASE" and site == "FA" and (p, "6MOS", "FA") in key_to_i], key=lambda x: int(x[3:]))
    base_fa_idx = [key_to_i[(p, "BASE", "FA")] for p in fa_pids]
    post_fa_idx = [key_to_i[(p, "6MOS", "FA")] for p in fa_pids]
    norm_idx = [key_to_i[k] for k in collapsed_keys if k[1] == "NORM"]

    dmed_fa = [float(col_arr_med[j] - col_arr_med[i]) for i, j in zip(base_fa_idx, post_fa_idx)]
    arr_qc = {
        "mean_dmed": round(float(np.mean(dmed_fa)), 4),
        "wilcoxon_p": round(float(stats.wilcoxon(dmed_fa, method="exact").pvalue), 5),
    }

    mod_z_fa, mod_l_fa = compute_module_scores(col_gene_expr, base_fa_idx)

    paired_fa = {}
    for mname in MODULES.keys():
        dz = [float(mod_z_fa[mname][key_to_i[(p, "6MOS", "FA")]] - mod_z_fa[mname][key_to_i[(p, "BASE", "FA")]]) for p in fa_pids]
        dl = [float(mod_l_fa[mname][key_to_i[(p, "6MOS", "FA")]] - mod_l_fa[mname][key_to_i[(p, "BASE", "FA")]]) for p in fa_pids]
        paired_fa[mname] = paired_stats(dz, dl)
    add_within_arm_fdr(paired_fa)

    centered_expr = {g: vec - col_arr_med for g, vec in col_gene_expr.items()}
    zstd_expr = {g: (vec - col_arr_med) / np.where(col_arr_sd > 1e-6, col_arr_sd, 1.0) for g, vec in col_gene_expr.items()}
    mz_cent, ml_cent = compute_module_scores(centered_expr, base_fa_idx)
    mz_zstd, ml_zstd = compute_module_scores(zstd_expr, base_fa_idx)
    sensitivity_qc = {}
    for mname in ("Immunofibroblast_ELS_niche", "Plasma_cell_longlived", "Fibrosis_ECM_pure"):
        dz_c = [float(mz_cent[mname][j] - mz_cent[mname][i]) for i, j in zip(base_fa_idx, post_fa_idx)]
        dl_c = [float(ml_cent[mname][j] - ml_cent[mname][i]) for i, j in zip(base_fa_idx, post_fa_idx)]
        dz_s = [float(mz_zstd[mname][j] - mz_zstd[mname][i]) for i, j in zip(base_fa_idx, post_fa_idx)]
        dl_s = [float(ml_zstd[mname][j] - ml_zstd[mname][i]) for i, j in zip(base_fa_idx, post_fa_idx)]
        sensitivity_qc[mname] = {
            "array_median_centered": paired_stats(dz_c, dl_c),
            "array_z_standardized": paired_stats(dz_s, dl_s),
        }

    healthy_ref = {}
    for mname in CORE_SIX:
        vb = mod_z_fa[mname][base_fa_idx]
        v6 = mod_z_fa[mname][post_fa_idx]
        vn = mod_z_fa[mname][norm_idx]
        _, p_bn = compute_auroc(vb, vn)
        _, p_6n = compute_auroc(v6, vn)
        healthy_ref[mname] = {
            "ssc_base_mean_z": round(float(np.mean(vb)), 4),
            "ssc_6m_mean_z": round(float(np.mean(v6)), 4),
            "healthy_mean_z": round(float(np.mean(vn)), 4),
            "base_vs_healthy_mwu_p": round(float(p_bn), 5),
            "m6_vs_healthy_mwu_p": round(float(p_6n), 5),
        }

    for p in fa_pids:
        i0 = key_to_i[(p, "BASE", "FA")]
        i1 = key_to_i[(p, "6MOS", "FA")]
        row = {
            "cohort": "GSE32413_SSc_SkinFA_RTX_6M",
            "organ": "SSc_Skin_Forearm",
            "drug": "Rituximab",
            "interval": "BASE_to_6MOS",
            "patient_id": p,
            "subgroup": "Forearm_Lesional",
        }
        for mname in CORE_SIX:
            row[f"{mname}_base_z"] = round(float(mod_z_fa[mname][i0]), 4)
            row[f"{mname}_dz"] = round(float(mod_z_fa[mname][i1] - mod_z_fa[mname][i0]), 4)
            row[f"{mname}_dlog2"] = round(float(mod_l_fa[mname][i1] - mod_l_fa[mname][i0]), 4)
        delta_rows.append(row)

    b_pids = sorted([p for (p, tp, site) in collapsed_keys if tp == "BASE" and site == "B" and (p, "6MOS", "B") in key_to_i], key=lambda x: int(x[3:]))
    base_b_idx = [key_to_i[(p, "BASE", "B")] for p in b_pids]
    mod_z_b, mod_l_b = compute_module_scores(col_gene_expr, base_b_idx)
    paired_back = {}
    for mname in CORE_SIX:
        dz = [float(mod_z_b[mname][key_to_i[(p, "6MOS", "B")]] - mod_z_b[mname][key_to_i[(p, "BASE", "B")]]) for p in b_pids]
        dl = [float(mod_l_b[mname][key_to_i[(p, "6MOS", "B")]] - mod_l_b[mname][key_to_i[(p, "BASE", "B")]]) for p in b_pids]
        paired_back[mname] = paired_stats(dz, dl)

    b_ifn = np.array([float(mod_z_fa["IFN_core"][key_to_i[(p, "BASE", "FA")]]) for p in fa_pids])
    b_fib = np.array([float(mod_z_fa["Fibrosis_ECM_pure"][key_to_i[(p, "BASE", "FA")]]) for p in fa_pids])
    t_fib = np.array([float(mod_z_fa["Fibrosis_ECM_pure"][key_to_i[(p, "6MOS", "FA")]]) for p in fa_pids])
    d_fib = t_fib - b_fib
    rho_ifn_dfib, p_ifn_dfib = stats.spearmanr(b_ifn, d_fib)
    rho_fib_dfib, p_fib_dfib = stats.spearmanr(b_fib, d_fib)
    rho_old_fib, p_old_fib = stats.spearmanr(0.5 * (b_fib + t_fib), d_fib)

    key_genes_fa = {}
    for g in ("MS4A1", "CD19", "TNFSF13B", "LTBR", "VCAM1", "ICAM1", "CXCL13", "CCL19", "COL1A1", "COL1A2", "COL3A1", "FN1", "TGFB1", "SFRP4", "COMP", "THBS1"):
        if g in col_gene_expr:
            dl = [float(col_gene_expr[g][key_to_i[(p, "6MOS", "FA")]] - col_gene_expr[g][key_to_i[(p, "BASE", "FA")]]) for p in fa_pids]
            key_genes_fa[g] = {
                "mean_dlog2": round(float(np.mean(dl)), 4),
                "wilcoxon_p": round(float(stats.wilcoxon(dl, method="exact").pvalue), 5),
                "n_neg": int(sum(x < 0 for x in dl)),
                "n_pos": int(sum(x > 0 for x in dl)),
            }

    els_sub = compute_els_subcircuits(col_gene_expr, base_fa_idx, post_fa_idx)

    return {
        "cohort": "GSE32413",
        "disease": "SSc",
        "organ": "Skin",
        "drug": "Rituximab (BASE->6MOS, orientation-corrected log2[Biopsy/UHR])",
        "dye_orientation_audit": dye_audit,
        "array_global_shift_qc": arr_qc,
        "n_paired_forearm": len(fa_pids),
        "forearm_patients": fa_pids,
        "n_paired_back": len(b_pids),
        "back_patients": b_pids,
        "n_healthy_controls": len(norm_idx),
        "paired_FA_BASE_to_6MOS": paired_fa,
        "normalization_sensitivity_FA": sensitivity_qc,
        "healthy_control_reference_FA": healthy_ref,
        "els_subcircuit_decomposition_FA": els_sub,
        "key_gene_dlog2_FA": key_genes_fa,
        "paired_Back_BASE_to_6MOS": paired_back,
        "fibrosis_correlations_FA": {
            "spearman_base_IFN_vs_dFibrosis": {"rho": round(float(rho_ifn_dfib), 4), "p": round(float(p_ifn_dfib), 5)},
            "spearman_base_Fib_vs_dFibrosis": {"rho": round(float(rho_fib_dfib), 4), "p": round(float(p_fib_dfib), 5)},
            "oldham_mean_Fib_vs_dFibrosis": {"rho": round(float(rho_old_fib), 4), "p": round(float(p_old_fib), 5)},
        },
    }


def analyze_gse55036_ssc_fresolimumab(delta_rows):
    pd_genes = {"THBS1", "SERPINE1", "COMP", "SFRP4"}
    samples, gene_expr, arr_meta = load_geo_gene_matrix("GSE55036", apply_log2=True, extra_genes=pd_genes, return_array_stats=True)
    by_pat = {}
    for s in samples:
        m = re.match(r"^Patient\s+(\d+)\s*-\s*skin[-\s]+(baseline|week\s*3/4|week\s*7|week\s*24)\s+visit$", s["title"].strip(), re.IGNORECASE)
        if not m:
            continue
        pid = "P" + m.group(1)
        tp_raw = re.sub(r"\s+", "", m.group(2).lower())
        tp_map = {"baseline": "W0", "week3/4": "W3_4", "week7": "W7", "week24": "W24"}
        tp = tp_map[tp_raw]
        dose = s["chars"][0].split(":", 1)[1].strip() if s["chars"] else ""
        entry = by_pat.setdefault(pid, {"dose": dose})
        entry[tp] = s["idx"]

    all_base_pids = sorted([p for p, d in by_pat.items() if "W0" in d], key=lambda x: int(x[1:]))
    base_idx = [by_pat[p]["W0"] for p in all_base_pids]
    mod_z, mod_log2 = compute_module_scores(gene_expr, base_idx)

    pids_w7 = [p for p in all_base_pids if "W7" in by_pat[p]]
    pids_w24 = [p for p in all_base_pids if "W24" in by_pat[p]]
    dmed_w7 = [float(arr_meta["array_medians"][by_pat[p]["W7"]] - arr_meta["array_medians"][by_pat[p]["W0"]]) for p in pids_w7]
    arr_qc = {
        "W7_mean_dmed": round(float(np.mean(dmed_w7)), 4),
        "W7_wilcoxon_p": round(float(stats.wilcoxon(dmed_w7, method="exact").pvalue), 5),
    }

    results_by_tp = {}
    for tp in ("W3_4", "W7", "W24"):
        pids_tp = [p for p in all_base_pids if tp in by_pat[p]]
        tp_res = {}
        for mname in MODULES.keys():
            dz = [float(mod_z[mname][by_pat[p][tp]] - mod_z[mname][by_pat[p]["W0"]]) for p in pids_tp]
            dl = [float(mod_log2[mname][by_pat[p][tp]] - mod_log2[mname][by_pat[p]["W0"]]) for p in pids_tp]
            tp_res[mname] = paired_stats(dz, dl)
        add_within_arm_fdr(tp_res)
        results_by_tp[f"W0_to_{tp}"] = {"n_pairs": len(pids_tp), "modules": tp_res}

    for tp_key, pids_tp in (("W7", pids_w7), ("W24", pids_w24)):
        for p in pids_tp:
            i0, i1 = by_pat[p]["W0"], by_pat[p][tp_key]
            row = {
                "cohort": f"GSE55036_SSc_Skin_AntiTGFb_{tp_key}",
                "organ": "SSc_Skin",
                "drug": "Fresolimumab_AntiTGFb",
                "interval": f"W0_to_{tp_key}",
                "patient_id": p,
                "subgroup": by_pat[p]["dose"],
            }
            for mname in CORE_SIX:
                row[f"{mname}_base_z"] = round(float(mod_z[mname][i0]), 4)
                row[f"{mname}_dz"] = round(float(mod_z[mname][i1] - mod_z[mname][i0]), 4)
                row[f"{mname}_dlog2"] = round(float(mod_log2[mname][i1] - mod_log2[mname][i0]), 4)
            delta_rows.append(row)

    b_ifn = np.array([float(mod_z["IFN_core"][by_pat[p]["W0"]]) for p in pids_w7])
    b_fib = np.array([float(mod_z["Fibrosis_ECM_pure"][by_pat[p]["W0"]]) for p in pids_w7])
    t_fib = np.array([float(mod_z["Fibrosis_ECM_pure"][by_pat[p]["W7"]]) for p in pids_w7])
    d_fib = t_fib - b_fib
    rho_ifn_dfib, p_ifn_dfib = stats.spearmanr(b_ifn, d_fib)
    rho_fib_dfib, p_fib_dfib = stats.spearmanr(b_fib, d_fib)
    rho_old_fib, p_old_fib = stats.spearmanr(0.5 * (b_fib + t_fib), d_fib)

    key_genes_w7 = {}
    for g in ("THBS1", "SERPINE1", "COMP", "SFRP4", "FN1", "TIMP1", "POSTN", "COL1A1", "COL1A2", "COL3A1", "ACTA2", "LOX", "TGFB1", "MS4A1"):
        if g in gene_expr:
            dl = [float(gene_expr[g][by_pat[p]["W7"]] - gene_expr[g][by_pat[p]["W0"]]) for p in pids_w7]
            key_genes_w7[g] = {
                "mean_dlog2": round(float(np.mean(dl)), 4),
                "wilcoxon_p": round(float(stats.wilcoxon(dl, method="exact").pvalue), 5),
                "n_neg": int(sum(x < 0 for x in dl)),
                "n_pos": int(sum(x > 0 for x in dl)),
            }

    els_sub_w7 = compute_els_subcircuits(gene_expr, [by_pat[p]["W0"] for p in pids_w7], [by_pat[p]["W7"] for p in pids_w7], z_base_idx=base_idx)
    els_sub_w24 = compute_els_subcircuits(gene_expr, [by_pat[p]["W0"] for p in pids_w24], [by_pat[p]["W24"] for p in pids_w24], z_base_idx=base_idx)

    return {
        "cohort": "GSE55036",
        "disease": "SSc",
        "organ": "Skin",
        "drug": "Fresolimumab (Anti-TGF-beta comparator)",
        "n_baseline_patients": len(all_base_pids),
        "gpl571_missing_core_gene": "TNFSF13B",
        "array_global_shift_qc": arr_qc,
        "longitudinal": results_by_tp,
        "els_subcircuit_decomposition_W7": els_sub_w7,
        "els_subcircuit_decomposition_W24": els_sub_w24,
        "key_gene_dlog2_W7": key_genes_w7,
        "fibrosis_correlations_W7": {
            "spearman_base_IFN_vs_dFibrosis": {"rho": round(float(rho_ifn_dfib), 4), "p": round(float(p_ifn_dfib), 5)},
            "spearman_base_Fib_vs_dFibrosis": {"rho": round(float(rho_fib_dfib), 4), "p": round(float(p_fib_dfib), 5)},
            "oldham_mean_Fib_vs_dFibrosis": {"rho": round(float(rho_old_fib), 4), "p": round(float(p_old_fib), 5)},
            "sd_fib_W0": round(float(np.std(b_fib, ddof=1)), 4),
            "sd_fib_W7": round(float(np.std(t_fib, ddof=1)), 4),
        },
    }


def load_pss_paper1_benchmarks():
    pss_dir = resolve_pss_results_dir()
    tr = json.load(open(os.path.join(pss_dir, "tractiss_emtab15225_validation.json"), encoding="utf-8"))
    em = json.load(open(os.path.join(pss_dir, "emexp1883_falsification_results.json"), encoding="utf-8"))

    by_pat = {}
    for r in tr["patient_trajectories"]:
        if r["arm"] == "RTX":
            by_pat.setdefault(r["patient_id"], {})[int(r["week"])] = r
    rtx_pids = sorted(by_pat.keys())
    tr_w48_dz = {}
    for mname in CORE_SIX:
        tr_w48_dz[mname] = [float(by_pat[p][48][f"{mname}_z"] - by_pat[p][0][f"{mname}_z"]) for p in rtx_pids]

    em_w12 = em["log2_primary"]["paired_dynamics_V0_to_V5"]
    return {
        "tractiss_w48_rtx_dz_by_module": tr_w48_dz,
        "tractiss_arm_deltas": {m: tr["arm_longitudinal_deltas"][m]["W0_to_W48"] for m in CORE_SIX},
        "emexp1883_w12_summary": {m: em_w12.get(m, {}) for m in CORE_SIX},
    }


def plot_cross_organ_figure(summary, delta_rows, pss_bench, out_png):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "BIZ UDGothic", "Yu Gothic"]
    plt.rcParams["axes.unicode_minus"] = False

    n_ra = summary["GSE24742"]["n_paired_patients"]
    n_ssc_rtx = summary["GSE32413"]["n_paired_forearm"]
    n_ssc_w7 = summary["GSE55036"]["longitudinal"]["W0_to_W7"]["n_pairs"]
    n_ssc_w24 = summary["GSE55036"]["longitudinal"]["W0_to_W24"]["n_pairs"]
    cohort_specs = [
        ("pSS Salivary\nRTX W48\n(n=5)", "TRACTISS_PSS", "#0B3C5D"),
        (f"RA Synovium\nRTX W12\n(n={n_ra})", "GSE24742_RA_Synovium_RTX_W12", "#1B6B52"),
        (f"SSc Skin FA\nRTX 6M\n(n={n_ssc_rtx})", "GSE32413_SSc_SkinFA_RTX_6M", "#2B7BBA"),
        (f"SSc Skin\nAnti-TGF-$\\beta$ W7\n(n={n_ssc_w7})", "GSE55036_SSc_Skin_AntiTGFb_W7", "#D95F02"),
        (f"SSc Skin\nAnti-TGF-$\\beta$ W24\n(n={n_ssc_w24})", "GSE55036_SSc_Skin_AntiTGFb_W24", "#993404"),
    ]

    nice_titles = {
        "CD20_Bcell_target": "CD20+ B-Cell Target",
        "Plasma_cell_longlived": "Long-Lived Plasma Cells",
        "IFN_core": "Type I IFN Core",
        "Immunofibroblast_ELS_niche": "ELS Immunofibroblast Niche",
        "Apoptosis_Damage_pure": "Tissue Apoptosis / Damage",
        "Fibrosis_ECM_pure": "ECM Fibrosis Program",
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.4), dpi=240)
    axes_flat = axes.flatten()
    rng = np.random.default_rng(42)

    for ax, mname in zip(axes_flat, CORE_SIX):
        means, sems, p_labels, pts_list, colors, xlabels = [], [], [], [], [], []
        for lbl, key, col in cohort_specs:
            xlabels.append(lbl)
            colors.append(col)
            if key == "TRACTISS_PSS":
                arr = np.array(pss_bench["tractiss_w48_rtx_dz_by_module"][mname], dtype=float)
                p_val = pss_bench["tractiss_arm_deltas"][mname]["mwu_exact_p"]
                p_tag = f"RCT p={p_val:.3f}" if p_val >= 0.001 else "RCT p<0.001"
            else:
                arr = np.array([float(r[f"{mname}_dz"]) for r in delta_rows if r["cohort"] == key], dtype=float)
                if key == "GSE24742_RA_Synovium_RTX_W12":
                    p_val = summary["GSE24742"]["paired_W0_to_W12"][mname]["wilcoxon_p_z"]
                elif key == "GSE32413_SSc_SkinFA_RTX_6M":
                    p_val = summary["GSE32413"]["paired_FA_BASE_to_6MOS"][mname]["wilcoxon_p_z"]
                elif key == "GSE55036_SSc_Skin_AntiTGFb_W7":
                    p_val = summary["GSE55036"]["longitudinal"]["W0_to_W7"]["modules"][mname]["wilcoxon_p_z"]
                else:
                    p_val = summary["GSE55036"]["longitudinal"]["W0_to_W24"]["modules"][mname]["wilcoxon_p_z"]
                p_tag = f"p={p_val:.3f}" if (p_val is not None and p_val >= 0.001) else "p<0.001"
            pts_list.append(arr)
            means.append(float(np.mean(arr)))
            sems.append(float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0)
            p_labels.append((p_val, p_tag))

        xp = np.arange(len(cohort_specs))
        ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)
        ax.bar(xp, means, yerr=sems, capsize=3.2, width=0.56, color=colors, alpha=0.76, edgecolor="#222222", linewidth=0.7, zorder=2)

        for xi, arr in enumerate(pts_list):
            jit = rng.uniform(-0.14, 0.14, size=len(arr))
            ax.scatter(np.full(len(arr), xi) + jit, arr, s=16, color="#111111", alpha=0.66, zorder=4)

        all_vals = np.concatenate(pts_list)
        y_lo = min(-1.45, float(np.min(all_vals)) - 0.32)
        y_hi = max(1.30, float(np.max(all_vals)) + 0.58)
        ax.set_ylim(y_lo, y_hi)

        for xi, (pv, ptag) in enumerate(p_labels):
            star = "***" if (pv is not None and pv < 0.001) else "**" if (pv is not None and pv < 0.01) else "*" if (pv is not None and pv < 0.05) else ""
            top_y = max(0.0, means[xi] + sems[xi], float(np.max(pts_list[xi]))) + 0.12
            if top_y > y_hi - 0.24:
                top_y = y_hi - 0.24
            fw = "bold" if star else "normal"
            tc = "#9E1B1B" if star else "#444444"
            ax.text(xi, top_y, f"{ptag}{star}", ha="center", va="bottom", fontsize=7.0, fontweight=fw, color=tc)

        ax.set_xticks(xp)
        ax.set_xticklabels(xlabels, fontsize=6.7)
        ax.set_ylabel(r"Longitudinal Shift ($\Delta Z$)", fontsize=8.4)
        ax.set_title(nice_titles[mname], fontsize=10.0, fontweight="bold", pad=7)
        ax.grid(True, axis="y", alpha=0.22, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(r"Cross-Organ Replication & Anti-TGF-$\beta$ Comparison of Locked Immunofibrosis Modules (pSS Salivary vs RA Synovium vs SSc Skin)", fontsize=11.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955], w_pad=1.8, h_pad=2.2)
    fig.savefig(out_png, dpi=240)
    plt.close(fig)


def main():
    delta_rows = []
    res_ra = analyze_gse24742_ra_rtx(delta_rows)
    res_ssc_rtx = analyze_gse32413_ssc_rtx(delta_rows)
    res_ssc_tgfb = analyze_gse55036_ssc_fresolimumab(delta_rows)
    pss_bench = load_pss_paper1_benchmarks()

    summary = {
        "GSE24742": res_ra,
        "GSE32413": res_ssc_rtx,
        "GSE55036": res_ssc_tgfb,
        "PSS_TRACTISS_W48_ref": pss_bench["tractiss_arm_deltas"],
        "PSS_EMEXP1883_W12_ref": pss_bench["emexp1883_w12_summary"],
    }

    out_json = os.path.join(RESULTS_DIR, "02_cross_organ_replication_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    out_csv = os.path.join(RESULTS_DIR, "02_cross_organ_paired_deltas.csv")
    fields = ["cohort", "organ", "drug", "interval", "patient_id", "subgroup"]
    for mname in CORE_SIX:
        fields.extend([f"{mname}_base_z", f"{mname}_dz", f"{mname}_dlog2"])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(delta_rows)

    out_png = os.path.join(FIGURES_DIR, "Figure1_CrossOrgan_AntiCD20_Replication.png")
    plot_cross_organ_figure(summary, delta_rows, pss_bench, out_png)

    print("=== GSE32413 DYE-ORIENTATION AUDIT ===")
    print(json.dumps(res_ssc_rtx["dye_orientation_audit"], indent=2))
    print("\n=== CROSS-ORGAN CORE-6 REPLICATION SUMMARY (mean Delta Z | exact Wilcoxon p | arm_q) ===")
    for mname in CORE_SIX:
        tr_r = pss_bench["tractiss_arm_deltas"][mname]
        ra_r = res_ra["paired_W0_to_W12"][mname]
        ssc_r = res_ssc_rtx["paired_FA_BASE_to_6MOS"][mname]
        tgf_w7 = res_ssc_tgfb["longitudinal"]["W0_to_W7"]["modules"][mname]
        tgf_w24 = res_ssc_tgfb["longitudinal"]["W0_to_W24"]["modules"][mname]
        print(
            f"{mname:28s} | pSS_W48={tr_r['rtx_mean_dz']:+.3f}(p={tr_r['mwu_exact_p']:.4f})"
            f" | RA_RTX={ra_r['mean_dz']:+.3f}(p={ra_r['wilcoxon_p_z']},q={ra_r['arm_fdr_q']})"
            f" | SSc_RTX={ssc_r['mean_dz']:+.3f}(p={ssc_r['wilcoxon_p_z']},q={ssc_r['arm_fdr_q']})"
            f" | aTGFb_W7={tgf_w7['mean_dz']:+.3f}(p={tgf_w7['wilcoxon_p_z']})"
            f" | aTGFb_W24={tgf_w24['mean_dz']:+.3f}(p={tgf_w24['wilcoxon_p_z']},q={tgf_w24['arm_fdr_q']})"
        )
    print("\n=== ELS SUB-CIRCUIT DECOMPOSITION (SSc RTX vs SSc Anti-TGFb W24) ===")
    for sname in ("ELS_Migration", "ELS_Adhesion_Stroma", "ELS_Survival_LT", "ELS_FAP_only", "ELS_common9"):
        a = res_ssc_rtx["els_subcircuit_decomposition_FA"]["subcircuits"][sname]
        b = res_ssc_tgfb["els_subcircuit_decomposition_W24"]["subcircuits"][sname]
        print(f"  {sname:22s} | SSc_RTX={a['mean_dz']:+.3f}(p={a['wilcoxon_p_z']}) | SSc_aTGFb_W24={b['mean_dz']:+.3f}(p={b['wilcoxon_p_z']})")
    print("Saved:", out_json, out_csv, out_png)


if __name__ == "__main__":
    main()
