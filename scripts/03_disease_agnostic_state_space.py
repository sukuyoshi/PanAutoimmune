import csv
import importlib
import json
import math
import os
import re
import sys
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

sys.path.insert(0, SCRIPT_DIR)
rep = importlib.import_module("02_cross_organ_rituximab_replication")

CORE_SIX = rep.CORE_SIX
CANONICAL_THREE = [
    "CD20_Bcell_target",
    "Immunofibroblast_ELS_niche",
    "Fibrosis_ECM_pure",
]
IFN_THREE = [
    "IFN_core",
    "Immunofibroblast_ELS_niche",
    "Fibrosis_ECM_pure",
]


def build_unified_trajectories():
    records = []

    pss_dir = rep.resolve_pss_results_dir()
    tr = json.load(open(os.path.join(pss_dir, "tractiss_emtab15225_validation.json"), encoding="utf-8"))
    by_pat_tr = {}
    for r in tr["patient_trajectories"]:
        by_pat_tr.setdefault((r["arm"], r["patient_id"]), {})[int(r["week"])] = r
    for (arm, pid), wmap in sorted(by_pat_tr.items()):
        if 0 in wmap and 48 in wmap:
            cid = "pSS_RTX_W48" if arm == "RTX" else "pSS_PBO_W48"
            rec = {
                "cohort_id": cid,
                "disease": "pSS",
                "organ": "Salivary_Gland",
                "drug": "Rituximab" if arm == "RTX" else "Placebo",
                "interval": "W0_to_W48",
                "patient_id": pid,
                "subgroup": arm,
                "t0": {},
                "t1": {},
                "dz": {},
            }
            for m in CORE_SIX:
                v0 = float(wmap[0][f"{m}_z"])
                v1 = float(wmap[48][f"{m}_z"])
                rec["t0"][m] = v0
                rec["t1"][m] = v1
                rec["dz"][m] = v1 - v0
            records.append(rec)

    s_ra, g_ra = rep.load_geo_gene_matrix("GSE24742", apply_log2=True)
    by_ra = {}
    for s in s_ra:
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
        entry = by_ra.setdefault(pid, {"response": ""})
        entry[tp] = s["idx"]
        if resp:
            entry["response"] = resp
    ra_pids = sorted([p for p, d in by_ra.items() if "T0" in d and "T12" in d], key=lambda x: int(x[3:]))
    ra_z, _ = rep.compute_module_scores(g_ra, [by_ra[p]["T0"] for p in ra_pids])
    for p in ra_pids:
        i0, i1 = by_ra[p]["T0"], by_ra[p]["T12"]
        rec = {
            "cohort_id": "RA_RTX_W12",
            "disease": "RA",
            "organ": "Synovium",
            "drug": "Rituximab",
            "interval": "W0_to_W12",
            "patient_id": p,
            "subgroup": by_ra[p]["response"],
            "t0": {},
            "t1": {},
            "dz": {},
        }
        for m in CORE_SIX:
            v0, v1 = float(ra_z[m][i0]), float(ra_z[m][i1])
            rec["t0"][m] = v0
            rec["t1"][m] = v1
            rec["dz"][m] = v1 - v0
        records.append(rec)

    s_45, g_45 = rep.load_geo_gene_matrix("GSE45867", apply_log2=False)
    by_45 = {"Tocilizumab": {}, "Methotrexate": {}}
    for s in s_45:
        m = re.match(r"^Synovial tissue\s+(prior|after)\s+to\s+(Tocilizumab|Methotrexate)\s+therapy,\s+repl\s+(\d+)$", s["title"].strip(), re.I)
        if not m:
            continue
        tp = "W0" if m.group(1).lower() == "prior" else "W12"
        arm = "Tocilizumab" if m.group(2).lower().startswith("toc") else "Methotrexate"
        pid = f"{arm[:3].upper()}{m.group(3)}"
        by_45[arm].setdefault(pid, {})[tp] = s["idx"]
    for arm, cid in (("Tocilizumab", "RA_TCZ_W12"), ("Methotrexate", "RA_MTX_W12")):
        pids_a = sorted([p for p, d in by_45[arm].items() if "W0" in d and "W12" in d], key=lambda x: int(x[3:]))
        za, _ = rep.compute_module_scores(g_45, [by_45[arm][p]["W0"] for p in pids_a])
        for p in pids_a:
            i0, i1 = by_45[arm][p]["W0"], by_45[arm][p]["W12"]
            rec = {
                "cohort_id": cid,
                "disease": "RA",
                "organ": "Synovium",
                "drug": arm,
                "interval": "W0_to_W12",
                "patient_id": p,
                "subgroup": arm,
                "t0": {},
                "t1": {},
                "dz": {},
            }
            for m in CORE_SIX:
                v0, v1 = float(za[m][i0]), float(za[m][i1])
                rec["t0"][m] = v0
                rec["t1"][m] = v1
                rec["dz"][m] = v1 - v0
            records.append(rec)

    s_32, g_32 = rep.load_geo_gene_matrix("GSE32413", apply_log2=False, negate_values=True)
    grp_32 = {}
    for s in s_32:
        head = s["source"].split(",")[0].strip()
        m = re.match(r"^(RIT\d+)_(PREBASE|BASE|6MOS|25MOS|36MOS)_(FA|B)(?:_r)?$", head)
        if m:
            grp_32.setdefault((m.group(1), m.group(2), m.group(3)), []).append(s["idx"])
    ckeys = sorted(grp_32.keys())
    cg_32 = {g: np.array([float(np.nanmean(vec[grp_32[k]])) for k in ckeys], dtype=float) for g, vec in g_32.items()}
    k2i = {k: i for i, k in enumerate(ckeys)}

    for site, cid, sub_lbl in (("FA", "SSc_FA_RTX_6M", "Forearm_Lesional"), ("B", "SSc_Back_RTX_6M", "Back_Skin")):
        pids_s = sorted([p for (p, tp, st) in ckeys if tp == "BASE" and st == site and (p, "6MOS", site) in k2i], key=lambda x: int(x[3:]))
        mz_s, _ = rep.compute_module_scores(cg_32, [k2i[(p, "BASE", site)] for p in pids_s])
        for p in pids_s:
            i0, i1 = k2i[(p, "BASE", site)], k2i[(p, "6MOS", site)]
            rec = {
                "cohort_id": cid,
                "disease": "SSc",
                "organ": "Skin_" + site,
                "drug": "Rituximab",
                "interval": "BASE_to_6MOS",
                "patient_id": p,
                "subgroup": sub_lbl,
                "t0": {},
                "t1": {},
                "dz": {},
            }
            for m in CORE_SIX:
                v0, v1 = float(mz_s[m][i0]), float(mz_s[m][i1])
                rec["t0"][m] = v0
                rec["t1"][m] = v1
                rec["dz"][m] = v1 - v0
            records.append(rec)

    s_55, g_55 = rep.load_geo_gene_matrix("GSE55036", apply_log2=True)
    by_55 = {}
    for s in s_55:
        m = re.match(r"^Patient\s+(\d+)\s*-\s*skin[-\s]+(baseline|week\s*3/4|week\s*7|week\s*24)\s+visit$", s["title"].strip(), re.I)
        if not m:
            continue
        pid = "P" + m.group(1)
        tp = {"baseline": "W0", "week3/4": "W3_4", "week7": "W7", "week24": "W24"}[re.sub(r"\s+", "", m.group(2).lower())]
        dose = s["chars"][0].split(":", 1)[1].strip() if s["chars"] else ""
        entry = by_55.setdefault(pid, {"dose": dose})
        entry[tp] = s["idx"]
    b55_pids = sorted([p for p, d in by_55.items() if "W0" in d], key=lambda x: int(x[1:]))
    z55, _ = rep.compute_module_scores(g_55, [by_55[p]["W0"] for p in b55_pids])
    for tp, cid in (("W7", "SSc_aTGFb_W7"), ("W24", "SSc_aTGFb_W24")):
        pids_tp = [p for p in b55_pids if tp in by_55[p]]
        for p in pids_tp:
            i0, i1 = by_55[p]["W0"], by_55[p][tp]
            rec = {
                "cohort_id": cid,
                "disease": "SSc",
                "organ": "Skin",
                "drug": "Fresolimumab_AntiTGFb",
                "interval": f"W0_to_{tp}",
                "patient_id": p,
                "subgroup": by_55[p]["dose"],
                "t0": {},
                "t1": {},
                "dz": {},
            }
            for m in CORE_SIX:
                v0, v1 = float(z55[m][i0]), float(z55[m][i1])
                rec["t0"][m] = v0
                rec["t1"][m] = v1
                rec["dz"][m] = v1 - v0
            records.append(rec)

    raw_cache = {
        "GSE24742": (g_ra, by_ra, ra_pids),
        "GSE45867": (g_45, by_45),
        "GSE32413": (cg_32, k2i, ckeys),
        "GSE55036": (g_55, by_55, b55_pids),
    }
    return records, raw_cache


def cosine_sim(u, v):
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def sign_flip_norm_perm_p(mat, n_perm=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    obs = float(np.linalg.norm(np.mean(mat, axis=0)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    means = (signs @ mat) / float(n)
    norms = np.linalg.norm(means, axis=1)
    return float((np.sum(norms >= obs) + 1) / (n_perm + 1))


def pair_cosine_perm_p(mat_a, mat_b, n_perm=10000, seed=42):
    rng = np.random.default_rng(seed)
    na, nb = mat_a.shape[0], mat_b.shape[0]
    obs = cosine_sim(np.mean(mat_a, axis=0), np.mean(mat_b, axis=0))
    sa = rng.choice([-1.0, 1.0], size=(n_perm, na))
    sb = rng.choice([-1.0, 1.0], size=(n_perm, nb))
    ma = (sa @ mat_a) / float(na)
    mb = (sb @ mat_b) / float(nb)
    dots = np.sum(ma * mb, axis=1)
    den = np.linalg.norm(ma, axis=1) * np.linalg.norm(mb, axis=1)
    coss = np.where(den > 1e-12, dots / den, 0.0)
    p_two = float((np.sum(np.abs(coss) >= abs(obs)) + 1) / (n_perm + 1))
    return obs, p_two


def paired_patient_cosine_perm_p(rec_a, rec_b, cols, n_perm=10000, seed=42):
    ma_map = {r["patient_id"]: np.array([r["dz"][m] for m in cols], dtype=float) for r in rec_a}
    mb_map = {r["patient_id"]: np.array([r["dz"][m] for m in cols], dtype=float) for r in rec_b}
    common = sorted(set(ma_map.keys()) & set(mb_map.keys()))
    Ma = np.array([ma_map[p] for p in common], dtype=float)
    Mb = np.array([mb_map[p] for p in common], dtype=float)
    obs = cosine_sim(np.mean(Ma, axis=0), np.mean(Mb, axis=0))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(common)))
    va = (signs @ Ma) / float(len(common))
    vb = (signs @ Mb) / float(len(common))
    dots = np.sum(va * vb, axis=1)
    den = np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
    coss = np.where(den > 1e-12, dots / den, 0.0)
    p_two = float((np.sum(np.abs(coss) >= abs(obs)) + 1) / (n_perm + 1))
    return len(common), obs, p_two


def analyze_state_space_vectors(records):
    cohort_order = [
        "pSS_RTX_W48",
        "pSS_PBO_W48",
        "RA_RTX_W12",
        "RA_TCZ_W12",
        "RA_MTX_W12",
        "SSc_FA_RTX_6M",
        "SSc_Back_RTX_6M",
        "SSc_aTGFb_W7",
        "SSc_aTGFb_W24",
    ]
    mats6 = {}
    mats3 = {}
    cohort_summaries = {}
    for cid in cohort_order:
        sub = [r for r in records if r["cohort_id"] == cid]
        M6 = np.array([[r["dz"][m] for m in CORE_SIX] for r in sub], dtype=float)
        M3 = np.array([[r["dz"][m] for m in CANONICAL_THREE] for r in sub], dtype=float)
        mats6[cid] = M6
        mats3[cid] = M3
        mean6 = np.mean(M6, axis=0)
        mean3 = np.mean(M3, axis=0)
        p6 = sign_flip_norm_perm_p(M6, n_perm=10000, seed=42)
        p3 = sign_flip_norm_perm_p(M3, n_perm=10000, seed=43)
        cohort_summaries[cid] = {
            "n_pairs": len(sub),
            "mean_dz_6d": {m: round(float(mean6[i]), 4) for i, m in enumerate(CORE_SIX)},
            "sem_dz_6d": {m: round(float(np.std(M6[:, i], ddof=1) / math.sqrt(len(sub))), 4) for i, m in enumerate(CORE_SIX)},
            "norm_6d": round(float(np.linalg.norm(mean6)), 4),
            "signflip_p_6d": round(p6, 5),
            "norm_3d": round(float(np.linalg.norm(mean3)), 4),
            "signflip_p_3d": round(p3, 5),
        }

    cos6 = {}
    cos3 = {}
    for c1 in cohort_order:
        cos6[c1] = {}
        cos3[c1] = {}
        for c2 in cohort_order:
            cos6[c1][c2] = round(cosine_sim(np.mean(mats6[c1], axis=0), np.mean(mats6[c2], axis=0)), 4)
            cos3[c1][c2] = round(cosine_sim(np.mean(mats3[c1], axis=0), np.mean(mats3[c2], axis=0)), 4)

    test_pairs = [
        ("pSS_RTX_W48", "RA_RTX_W12"),
        ("pSS_RTX_W48", "pSS_PBO_W48"),
        ("pSS_RTX_W48", "SSc_FA_RTX_6M"),
        ("RA_RTX_W12", "SSc_FA_RTX_6M"),
        ("RA_RTX_W12", "RA_TCZ_W12"),
        ("SSc_FA_RTX_6M", "SSc_aTGFb_W7"),
        ("SSc_FA_RTX_6M", "SSc_aTGFb_W24"),
        ("SSc_FA_RTX_6M", "SSc_Back_RTX_6M"),
    ]
    key_pair_tests = {}
    for k, (c1, c2) in enumerate(test_pairs):
        obs6, p2_6 = pair_cosine_perm_p(mats6[c1], mats6[c2], n_perm=10000, seed=100 + k)
        obs3, p2_3 = pair_cosine_perm_p(mats3[c1], mats3[c2], n_perm=10000, seed=200 + k)
        key_pair_tests[f"{c1}__vs__{c2}"] = {
            "cosine_6d": round(obs6, 4),
            "perm_p_two_sided_6d": round(p2_6, 5),
            "cosine_3d": round(obs3, 4),
            "perm_p_two_sided_3d": round(p2_3, 5),
        }

    r_w7 = [r for r in records if r["cohort_id"] == "SSc_aTGFb_W7"]
    r_w24 = [r for r in records if r["cohort_id"] == "SSc_aTGFb_W24"]
    nc, obs6_p, p6_p = paired_patient_cosine_perm_p(r_w7, r_w24, CORE_SIX, n_perm=10000, seed=301)
    _, obs3_p, p3_p = paired_patient_cosine_perm_p(r_w7, r_w24, CANONICAL_THREE, n_perm=10000, seed=302)
    key_pair_tests["SSc_aTGFb_W7__vs__SSc_aTGFb_W24_paired_common"] = {
        "n_common_patients": nc,
        "cosine_6d": round(obs6_p, 4),
        "paired_perm_p_two_sided_6d": round(p6_p, 5),
        "cosine_3d": round(obs3_p, 4),
        "paired_perm_p_two_sided_3d": round(p3_p, 5),
    }

    return cohort_order, cohort_summaries, cos6, cos3, key_pair_tests


def compare_two_arms(rec_a, rec_b):
    res_m = {}
    p_list = []
    for m in CORE_SIX:
        a = np.array([r["dz"][m] for r in rec_a], dtype=float)
        b = np.array([r["dz"][m] for r in rec_b], dtype=float)
        mwu = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
        auc = float(mwu.statistic) / float(len(a) * len(b))
        cliff = 2.0 * auc - 1.0
        a_pos, a_neg = int(np.sum(a > 0)), int(np.sum(a <= 0))
        b_pos, b_neg = int(np.sum(b > 0)), int(np.sum(b <= 0))
        _, fisher_p = stats.fisher_exact([[a_pos, a_neg], [b_pos, b_neg]], alternative="two-sided")
        p_list.append(float(mwu.pvalue))
        res_m[m] = {
            "arm_a_mean_dz": round(float(np.mean(a)), 4),
            "arm_b_mean_dz": round(float(np.mean(b)), 4),
            "diff_a_minus_b": round(float(np.mean(a) - np.mean(b)), 4),
            "mwu_exact_p": round(float(mwu.pvalue), 5),
            "auroc_a_higher": round(auc, 4),
            "cliffs_delta": round(cliff, 4),
            "arm_a_pos_frac": f"{a_pos}/{len(a)}",
            "arm_b_pos_frac": f"{b_pos}/{len(b)}",
            "sign_fisher_exact_p": round(float(fisher_p), 5),
        }
    q_list = rep.bh_fdr(p_list)
    for m, qv in zip(CORE_SIX, q_list):
        res_m[m]["bh_fdr_q"] = qv
    return res_m


def analyze_same_organ_comparisons(records, raw_cache):
    out = {}
    ra_rtx = [r for r in records if r["cohort_id"] == "RA_RTX_W12"]
    ra_tcz = [r for r in records if r["cohort_id"] == "RA_TCZ_W12"]
    ra_mtx = [r for r in records if r["cohort_id"] == "RA_MTX_W12"]
    out["RA_RTX_W12_vs_RA_TCZ_W12"] = compare_two_arms(ra_rtx, ra_tcz)
    out["RA_TCZ_W12_vs_RA_MTX_W12"] = compare_two_arms(ra_tcz, ra_mtx)

    ssc_rtx = [r for r in records if r["cohort_id"] == "SSc_FA_RTX_6M"]
    ssc_w7 = [r for r in records if r["cohort_id"] == "SSc_aTGFb_W7"]
    ssc_w24 = [r for r in records if r["cohort_id"] == "SSc_aTGFb_W24"]
    out["SSc_FA_RTX_6M_vs_SSc_aTGFb_W7"] = compare_two_arms(ssc_rtx, ssc_w7)
    out["SSc_FA_RTX_6M_vs_SSc_aTGFb_W24"] = compare_two_arms(ssc_rtx, ssc_w24)

    cg_32, k2i, ckeys = raw_cache["GSE32413"]
    fa_p = sorted([p for (p, tp, st) in ckeys if tp == "BASE" and st == "FA" and (p, "6MOS", "FA") in k2i], key=lambda x: int(x[3:]))
    mz32_c9, _ = rep.compute_module_scores(cg_32, [k2i[(p, "BASE", "FA")] for p in fa_p], module_dict={"ELS_common9": rep.ELS_COMMON9})
    dz32_c9 = np.array([float(mz32_c9["ELS_common9"][k2i[(p, "6MOS", "FA")]] - mz32_c9["ELS_common9"][k2i[(p, "BASE", "FA")]]) for p in fa_p])

    g_55, by_55, b55_pids = raw_cache["GSE55036"]
    mz55_c9, _ = rep.compute_module_scores(g_55, [by_55[p]["W0"] for p in b55_pids], module_dict={"ELS_common9": rep.ELS_COMMON9})
    c9_comp = {}
    for tp in ("W7", "W24"):
        ptp = [p for p in b55_pids if tp in by_55[p]]
        dz55_c9 = np.array([float(mz55_c9["ELS_common9"][by_55[p][tp]] - mz55_c9["ELS_common9"][by_55[p]["W0"]]) for p in ptp])
        mwu = stats.mannwhitneyu(dz32_c9, dz55_c9, alternative="two-sided", method="exact")
        auc = float(mwu.statistic) / float(len(dz32_c9) * len(dz55_c9))
        c9_comp[f"SSc_FA_RTX_vs_aTGFb_{tp}_common9"] = {
            "rtx_common9_mean_dz": round(float(np.mean(dz32_c9)), 4),
            "atgfb_common9_mean_dz": round(float(np.mean(dz55_c9)), 4),
            "mwu_exact_p": round(float(mwu.pvalue), 5),
            "cliffs_delta": round(2.0 * auc - 1.0, 4),
        }
    out["SSc_ELS_common9_sensitivity"] = c9_comp
    return out


def analyze_baseline_and_dedup_pca(records):
    ra = [r for r in records if r["cohort_id"] == "RA_RTX_W12"]
    indices = {
        "S_B_vs_Fib": lambda r: r["t0"]["CD20_Bcell_target"] - r["t0"]["Fibrosis_ECM_pure"],
        "S_Immune_vs_Scar": lambda r: 0.5 * (r["t0"]["CD20_Bcell_target"] + r["t0"]["Plasma_cell_longlived"]) - 0.5 * (r["t0"]["Fibrosis_ECM_pure"] + r["t0"]["Apoptosis_Damage_pure"]),
        "Z_CD20_only": lambda r: r["t0"]["CD20_Bcell_target"],
        "Neg_Z_Fibrosis_only": lambda r: -r["t0"]["Fibrosis_ECM_pure"],
    }
    ra_eval = {}
    for iname, fn in indices.items():
        gm = [fn(r) for r in ra if "Poor" not in r["subgroup"]]
        pr = [fn(r) for r in ra if "Poor" in r["subgroup"]]
        good = [fn(r) for r in ra if "Good" in r["subgroup"]]
        non_good = [fn(r) for r in ra if "Good" not in r["subgroup"]]
        auc_gm, p_gm = rep.compute_auroc(gm, pr)
        auc_g, p_g = rep.compute_auroc(good, non_good)
        ra_eval[iname] = {
            "good_mod_mean": round(float(np.mean(gm)), 4),
            "poor_mean": round(float(np.mean(pr)), 4),
            "auroc_good_mod_vs_poor": round(float(auc_gm), 4),
            "mwu_p_good_mod_vs_poor": round(float(p_gm), 5),
            "auroc_good_vs_other": round(float(auc_g), 4),
            "mwu_p_good_vs_other": round(float(p_g), 5),
        }

    pca_sets = {
        "dedup_primary_45_W7": ["pSS_RTX_W48", "pSS_PBO_W48", "RA_RTX_W12", "SSc_FA_RTX_6M", "SSc_aTGFb_W7"],
        "dedup_primary_41_W24": ["pSS_RTX_W48", "pSS_PBO_W48", "RA_RTX_W12", "SSc_FA_RTX_6M", "SSc_aTGFb_W24"],
        "dedup_all_low_turnover_65_W7": ["pSS_RTX_W48", "pSS_PBO_W48", "RA_RTX_W12", "RA_TCZ_W12", "RA_MTX_W12", "SSc_FA_RTX_6M", "SSc_aTGFb_W7"],
    }
    pca_out = {}
    for pname, cids in pca_sets.items():
        sub = [r for r in records if r["cohort_id"] in cids]
        X_dz = np.array([[r["dz"][m] for m in CORE_SIX] for r in sub], dtype=float)
        sd = np.std(X_dz, axis=0, ddof=1)
        X_std = (X_dz - np.mean(X_dz, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
        pca = PCA(n_components=3)
        pcs = pca.fit_transform(X_std)
        c_pc2 = pca.components_[1].copy()
        if c_pc2[0] < 0:
            c_pc2 = -c_pc2
            pcs[:, 1] = -pcs[:, 1]
        centroids = {}
        for cid in cids:
            idx = [i for i, r in enumerate(sub) if r["cohort_id"] == cid]
            centroids[cid] = {
                "n": len(idx),
                "pc1_mean": round(float(np.mean(pcs[idx, 0])), 4),
                "pc2_mean": round(float(np.mean(pcs[idx, 1])), 4),
            }
        pca_out[pname] = {
            "n_unique_patients": len(sub),
            "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "pc1_loadings": {m: round(float(pca.components_[0, i]), 4) for i, m in enumerate(CORE_SIX)},
            "pc2_loadings": {m: round(float(c_pc2[i]), 4) for i, m in enumerate(CORE_SIX)},
            "cohort_centroids_pc1_pc2": centroids,
        }
    return {"ra_baseline_stratification": ra_eval, "unsupervised_pca_dedup": pca_out}


def eval_nested_two_tp_lopocv(gene_expr, pairs_idx, axis_mods, lam_grid=(1.0, 2.0, 5.0)):
    n = len(pairs_idx)
    out = {}
    for lam in lam_grid:
        y_true = np.zeros((n, len(axis_mods)), dtype=float)
        y_pred = np.zeros((n, len(axis_mods)), dtype=float)
        y_pers = np.zeros((n, len(axis_mods)), dtype=float)
        y_drift = np.zeros((n, len(axis_mods)), dtype=float)
        for i in range(n):
            tr_idx = [j for j in range(n) if j != i]
            mz, _ = rep.compute_module_scores(gene_expr, [pairs_idx[j][0] for j in tr_idx])
            X0_tr = np.array([[float(mz[m][pairs_idx[j][0]]) for m in axis_mods] for j in tr_idx], dtype=float)
            X1_tr = np.array([[float(mz[m][pairs_idx[j][1]]) for m in axis_mods] for j in tr_idx], dtype=float)
            x0_te = np.array([float(mz[m][pairs_idx[i][0]]) for m in axis_mods], dtype=float)
            x1_te = np.array([float(mz[m][pairs_idx[i][1]]) for m in axis_mods], dtype=float)
            mu0, mu1 = np.mean(X0_tr, axis=0), np.mean(X1_tr, axis=0)
            Xc, Yc = X0_tr - mu0, X1_tr - mu1
            W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
            y_true[i] = x1_te
            y_pred[i] = mu1 + (x0_te - mu0) @ W
            y_pers[i] = x0_te
            y_drift[i] = x0_te + np.mean(X1_tr - X0_tr, axis=0)
        mse_lin = float(np.mean((y_true - y_pred) ** 2))
        mse_drift = float(np.mean((y_true - y_drift) ** 2))
        mse_pers = float(np.mean((y_true - y_pers) ** 2))
        mse_mean = float(np.mean((y_true - np.mean(y_true, axis=0)) ** 2))
        out[f"ridge_{lam}"] = {
            "mse_linear": round(mse_lin, 4),
            "mse_constant_drift": round(mse_drift, 4),
            "mse_persistence": round(mse_pers, 4),
            "r2_vs_mean": round(1.0 - mse_lin / mse_mean, 4),
            "skill_vs_persistence": round(1.0 - mse_lin / mse_pers, 4),
            "skill_vs_drift": round(1.0 - mse_lin / mse_drift, 4),
        }
    return out


def eval_nested_multi_tp_lopocv(gene_expr, by_pat, pids, step_pairs, axis_mods, lam_grid=(1.0, 2.0, 5.0)):
    out = {}
    for lam in lam_grid:
        yt_l, yp_l, y0_l, yd_l = [], [], [], []
        for p_te in pids:
            tr_p = [p for p in pids if p != p_te]
            mz, _ = rep.compute_module_scores(gene_expr, [by_pat[p]["W0"] for p in tr_p])
            X_tr, Y_tr, X_te, Y_te = [], [], [], []
            for p in tr_p:
                for t0, t1, dt in step_pairs:
                    if t0 in by_pat[p] and t1 in by_pat[p]:
                        v0 = np.array([float(mz[m][by_pat[p][t0]]) for m in axis_mods], dtype=float)
                        v1 = np.array([float(mz[m][by_pat[p][t1]]) for m in axis_mods], dtype=float)
                        X_tr.append(np.concatenate([v0, [math.log(dt + 1.0)]]))
                        Y_tr.append(v1)
            for t0, t1, dt in step_pairs:
                if t0 in by_pat[p_te] and t1 in by_pat[p_te]:
                    v0 = np.array([float(mz[m][by_pat[p_te][t0]]) for m in axis_mods], dtype=float)
                    v1 = np.array([float(mz[m][by_pat[p_te][t1]]) for m in axis_mods], dtype=float)
                    X_te.append(np.concatenate([v0, [math.log(dt + 1.0)]]))
                    Y_te.append(v1)
            if not X_te:
                continue
            X_tr, Y_tr, X_te, Y_te = np.array(X_tr), np.array(Y_tr), np.array(X_te), np.array(Y_te)
            mu_x, mu_y = np.mean(X_tr, axis=0), np.mean(Y_tr, axis=0)
            Xc, Yc = X_tr - mu_x, Y_tr - mu_y
            W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
            pred = mu_y + (X_te - mu_x) @ W
            drift = np.mean(Y_tr - X_tr[:, :3], axis=0)
            yt_l.append(Y_te)
            yp_l.append(pred)
            y0_l.append(X_te[:, :3])
            yd_l.append(X_te[:, :3] + drift)
        YT, YP, Y0, YD = np.vstack(yt_l), np.vstack(yp_l), np.vstack(y0_l), np.vstack(yd_l)
        mse_lin = float(np.mean((YT - YP) ** 2))
        mse_pers = float(np.mean((YT - Y0) ** 2))
        mse_drift = float(np.mean((YT - YD) ** 2))
        mse_mean = float(np.mean((YT - np.mean(YT, axis=0)) ** 2))
        per_mod = {}
        for j, mn in enumerate(axis_mods):
            ml = float(np.mean((YT[:, j] - YP[:, j]) ** 2))
            mm = float(np.mean((YT[:, j] - np.mean(YT[:, j])) ** 2))
            mp = float(np.mean((YT[:, j] - Y0[:, j]) ** 2))
            per_mod[mn] = {
                "r2_vs_mean": round(1.0 - ml / mm, 4),
                "skill_vs_persistence": round(1.0 - ml / mp, 4),
            }
        out[f"ridge_{lam}"] = {
            "n_transitions": int(len(YT)),
            "mse_linear": round(mse_lin, 4),
            "mse_constant_drift": round(mse_drift, 4),
            "mse_persistence": round(mse_pers, 4),
            "r2_vs_mean": round(1.0 - mse_lin / mse_mean, 4),
            "skill_vs_persistence": round(1.0 - mse_lin / mse_pers, 4),
            "skill_vs_drift": round(1.0 - mse_lin / mse_drift, 4),
            "by_module": per_mod,
        }
    return out


def analyze_strict_nested_identifiability(raw_cache):
    g_ra, by_ra, ra_pids = raw_cache["GSE24742"]
    g_45, by_45 = raw_cache["GSE45867"]
    cg_32, k2i, ckeys = raw_cache["GSE32413"]
    g_55, by_55, b55_pids = raw_cache["GSE55036"]

    fa_pids = sorted([p for (p, tp, st) in ckeys if tp == "BASE" and st == "FA" and (p, "6MOS", "FA") in k2i], key=lambda x: int(x[3:]))
    tcz_pids = sorted([p for p, d in by_45["Tocilizumab"].items() if "W0" in d and "W12" in d], key=lambda x: int(x[3:]))
    w7_pids = [p for p in b55_pids if "W7" in by_55[p]]
    w24_pids = [p for p in b55_pids if "W24" in by_55[p]]

    two_tp_specs = {
        "RA_RTX_W12": (g_ra, [(by_ra[p]["T0"], by_ra[p]["T12"]) for p in ra_pids]),
        "RA_TCZ_W12": (g_45, [(by_45["Tocilizumab"][p]["W0"], by_45["Tocilizumab"][p]["W12"]) for p in tcz_pids]),
        "SSc_FA_RTX_6M": (cg_32, [(k2i[(p, "BASE", "FA")], k2i[(p, "6MOS", "FA")]) for p in fa_pids]),
        "SSc_aTGFb_W7": (g_55, [(by_55[p]["W0"], by_55[p]["W7"]) for p in w7_pids]),
        "SSc_aTGFb_W24": (g_55, [(by_55[p]["W0"], by_55[p]["W24"]) for p in w24_pids]),
    }

    out = {"two_timepoint_nested_lopocv": {}, "four_timepoint_ssc_nested_lopocv": {}}
    for cid, (gexpr, pairs_idx) in two_tp_specs.items():
        out["two_timepoint_nested_lopocv"][cid] = {
            "n_pairs": len(pairs_idx),
            "canonical3_CD20_ELS_Fib": eval_nested_two_tp_lopocv(gexpr, pairs_idx, CANONICAL_THREE),
            "ifn3_IFN_ELS_Fib": eval_nested_two_tp_lopocv(gexpr, pairs_idx, IFN_THREE),
        }

    steps55 = [("W0", "W3_4", 3.5), ("W3_4", "W7", 3.5), ("W7", "W24", 17.0)]
    out["four_timepoint_ssc_nested_lopocv"] = {
        "cohort": "GSE55036",
        "n_patients": len(b55_pids),
        "canonical3_CD20_ELS_Fib": eval_nested_multi_tp_lopocv(g_55, by_55, b55_pids, steps55, CANONICAL_THREE),
        "ifn3_IFN_ELS_Fib": eval_nested_multi_tp_lopocv(g_55, by_55, b55_pids, steps55, IFN_THREE),
    }
    return out


def plot_state_space_figure(records, cos6, same_org, prev02, ra_tcz_sub, out_png):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "BIZ UDGothic", "Yu Gothic"]
    plt.rcParams["axes.unicode_minus"] = False

    styles = {
        "pSS_RTX_W48": ("pSS Salivary RTX W48 (n=5)", "#0B3C5D", "o"),
        "pSS_PBO_W48": ("pSS Salivary Placebo W48 (n=4)", "#7A8B99", "s"),
        "RA_RTX_W12": ("RA Synovium RTX W12 (n=12)", "#1B6B52", "^"),
        "RA_TCZ_W12": ("RA Synovium TCZ W12 (n=12)", "#7B2CBF", "*"),
        "SSc_FA_RTX_6M": ("SSc Skin FA RTX 6M (n=10)", "#1F78B4", "D"),
        "SSc_aTGFb_W24": (r"SSc Skin Anti-TGF-$\beta$ W24 (n=10)", "#993404", "P"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.8), dpi=240)

    ax = axes[0, 0]
    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax.axhspan(-1.45, -0.35, color="#EBF5FB", alpha=0.32, zorder=0)
    ax.text(-1.58, -1.36, "ELS Niche Suppression Zone", fontsize=7.6, color="#1B4F72", fontweight="bold")

    offsets_a = {
        "pSS_RTX_W48": (-0.06, 0.14, "right"),
        "pSS_PBO_W48": (0.07, 0.11, "left"),
        "RA_RTX_W12": (-0.10, 0.16, "right"),
        "RA_TCZ_W12": (0.10, -0.05, "left"),
        "SSc_FA_RTX_6M": (0.10, -0.03, "left"),
        "SSc_aTGFb_W24": (-0.06, -0.18, "right"),
    }
    labels_a = {
        "pSS_RTX_W48": "pSS RTX W48\n(CD20 p=0.016*)",
        "pSS_PBO_W48": "pSS Placebo",
        "RA_RTX_W12": "RA RTX W12",
        "RA_TCZ_W12": "RA TCZ W12\n(ELS p=0.002**)",
        "SSc_FA_RTX_6M": "SSc FA RTX 6M\n(ELS p=0.002**)",
        "SSc_aTGFb_W24": r"SSc Anti-TGF-$\beta$ W24" + "\n(ELS p=0.049*)",
    }

    for cid, (lbl, col, mk) in styles.items():
        sub = [r for r in records if r["cohort_id"] == cid]
        xs = np.array([r["dz"]["CD20_Bcell_target"] for r in sub])
        ys = np.array([r["dz"]["Immunofibroblast_ELS_niche"] for r in sub])
        ax.scatter(xs, ys, s=20, color=col, marker=mk, alpha=0.25, zorder=2)
        mx, my = float(np.mean(xs)), float(np.mean(ys))
        ax.annotate("", xy=(mx, my), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, mutation_scale=13), zorder=4)
        ms = 105 if mk == "*" else 66
        ax.scatter([mx], [my], s=ms, color=col, marker=mk, edgecolor="#111111", linewidth=0.8, label=lbl, zorder=5)
        dx, dy, ha = offsets_a[cid]
        ax.text(mx + dx, my + dy, labels_a[cid], fontsize=7.3, color=col, fontweight="bold", ha=ha, va="center", zorder=6)

    ax.set_xlim(-1.65, 1.35)
    ax.set_ylim(-1.45, 1.15)
    ax.set_xlabel(r"CD20+ B-Cell Target Shift ($\Delta Z$)", fontsize=9.0)
    ax.set_ylabel(r"ELS Immunofibroblast Niche Shift ($\Delta Z$)", fontsize=9.0)
    ax.set_title("A. Phase Plane: B-Cell Target vs ELS Niche (Orientation-Corrected)", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, alpha=0.22, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.90)

    ax = axes[0, 1]
    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax.axhspan(-0.35, 0.35, color="#EAECEE", alpha=0.75, zorder=0)
    ax.text(-1.56, 0.42, "Fibrosis Lock Zone (all low-turnover arms non-significant in ECM core)", fontsize=7.4, color="#4D5656", fontweight="bold")

    offsets_b = {
        "pSS_RTX_W48": (-0.06, 0.14, "right"),
        "pSS_PBO_W48": (0.08, 0.08, "left"),
        "RA_RTX_W12": (0.06, 0.16, "left"),
        "RA_TCZ_W12": (-0.06, -0.16, "right"),
        "SSc_FA_RTX_6M": (-0.08, -0.22, "right"),
        "SSc_aTGFb_W24": (0.08, -0.20, "left"),
    }
    labels_b = {
        "pSS_RTX_W48": "pSS RTX",
        "pSS_PBO_W48": "pSS Placebo",
        "RA_RTX_W12": "RA RTX",
        "RA_TCZ_W12": "RA TCZ",
        "SSc_FA_RTX_6M": "SSc FA RTX",
        "SSc_aTGFb_W24": r"SSc aTGF-$\beta$ W24",
    }

    for cid, (lbl, col, mk) in styles.items():
        sub = [r for r in records if r["cohort_id"] == cid]
        xs = np.array([r["dz"]["Immunofibroblast_ELS_niche"] for r in sub])
        ys = np.array([r["dz"]["Fibrosis_ECM_pure"] for r in sub])
        ax.scatter(xs, ys, s=20, color=col, marker=mk, alpha=0.25, zorder=2)
        mx, my = float(np.mean(xs)), float(np.mean(ys))
        ax.annotate("", xy=(mx, my), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, mutation_scale=13), zorder=4)
        ms = 105 if mk == "*" else 66
        ax.scatter([mx], [my], s=ms, color=col, marker=mk, edgecolor="#111111", linewidth=0.8, zorder=5)
        dx, dy, ha = offsets_b[cid]
        ax.text(mx + dx, my + dy, labels_b[cid], fontsize=7.4, color=col, fontweight="bold", ha=ha, va="center", zorder=6)

    ax.set_xlim(-1.65, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel(r"ELS Immunofibroblast Niche Shift ($\Delta Z$)", fontsize=9.0)
    ax.set_ylabel(r"ECM Fibrosis Program Shift ($\Delta Z$)", fontsize=9.0)
    ax.set_title("B. ELS-to-ECM Barrier Plane: ECM Immobility Despite ELS Suppression", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, alpha=0.22, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1, 0]
    disp_order = [
        "pSS_RTX_W48",
        "RA_RTX_W12",
        "RA_TCZ_W12",
        "SSc_FA_RTX_6M",
        "SSc_aTGFb_W7",
        "SSc_aTGFb_W24",
        "pSS_PBO_W48",
    ]
    disp_labels = [
        "pSS RTX W48",
        "RA RTX W12",
        "RA TCZ W12",
        "SSc FA RTX 6M",
        r"SSc aTGF-$\beta$ W7",
        r"SSc aTGF-$\beta$ W24",
        "pSS Placebo",
    ]
    mat_c = np.array([[cos6[r][c] for c in disp_order] for r in disp_order], dtype=float)
    im = ax.imshow(mat_c, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(disp_order)))
    ax.set_yticks(np.arange(len(disp_order)))
    ax.set_xticklabels(disp_labels, rotation=32, ha="right", fontsize=8.0)
    ax.set_yticklabels(disp_labels, fontsize=8.0)
    for i in range(len(disp_order)):
        for j in range(len(disp_order)):
            val = mat_c[i, j]
            tc = "#FFFFFF" if abs(val) > 0.58 else "#111111"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.6, color=tc, fontweight="bold" if i != j and abs(val) >= 0.60 else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("6D Trajectory Cosine Similarity", fontsize=8.3)
    ax.set_title("C. Cross-Organ 6D Trajectory Vector Alignment Matrix", fontsize=10.2, fontweight="bold", pad=8)

    ax = axes[1, 1]
    ssc_rtx_sub = prev02["GSE32413"]["els_subcircuit_decomposition_FA"]["subcircuits"]
    ssc_tgf_sub = prev02["GSE55036"]["els_subcircuit_decomposition_W24"]["subcircuits"]
    ra_rtx_sub = prev02["GSE24742"]["els_subcircuit_decomposition"]["subcircuits"]

    sub_keys = ["ELS_Migration", "ELS_Adhesion_Stroma", "ELS_Survival_LT", "ELS_FAP_only"]
    sub_lbls = ["Migration\n(CXCL13/CCL19/21)", "Adhesion\n(PDPN/ICAM1/VCAM1)", "Survival / LT\n(BAFF*/IL7/LTBR)", "FAP\n(ECM-linked)"]
    x = np.arange(len(sub_keys))
    w = 0.20
    v_ra = [ra_rtx_sub[k]["mean_dz"] for k in sub_keys]
    v_tcz = [ra_tcz_sub[k]["mean_dz"] for k in sub_keys]
    v_ssc_rtx = [ssc_rtx_sub[k]["mean_dz"] for k in sub_keys]
    v_ssc_tgf = [ssc_tgf_sub[k]["mean_dz"] for k in sub_keys]
    p_tcz = [ra_tcz_sub[k]["wilcoxon_p_z"] for k in sub_keys]
    p_ssc_rtx = [ssc_rtx_sub[k]["wilcoxon_p_z"] for k in sub_keys]
    p_ssc_tgf = [ssc_tgf_sub[k]["wilcoxon_p_z"] for k in sub_keys]

    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax.bar(x - 1.5 * w, v_ra, width=w, color="#1B6B52", alpha=0.84, edgecolor="#222222", lw=0.6, label="RA RTX W12 (n=12)")
    ax.bar(x - 0.5 * w, v_tcz, width=w, color="#7B2CBF", alpha=0.84, edgecolor="#222222", lw=0.6, label="RA TCZ W12 (n=12)")
    ax.bar(x + 0.5 * w, v_ssc_rtx, width=w, color="#1F78B4", alpha=0.84, edgecolor="#222222", lw=0.6, label="SSc FA RTX 6M (n=10)")
    ax.bar(x + 1.5 * w, v_ssc_tgf, width=w, color="#993404", alpha=0.84, edgecolor="#222222", lw=0.6, label=r"SSc Anti-TGF-$\beta$ W24 (n=10)")

    for j in range(len(sub_keys)):
        if p_tcz[j] is not None and p_tcz[j] < 0.05:
            st = "***" if p_tcz[j] < 0.001 else "**" if p_tcz[j] < 0.01 else "*"
            ax.text(x[j] - 0.5 * w, v_tcz[j] - 0.04, st, ha="center", va="top", fontsize=8.5, fontweight="bold", color="#5A189A")
        if p_ssc_rtx[j] is not None and p_ssc_rtx[j] < 0.01:
            ax.text(x[j] + 0.5 * w, v_ssc_rtx[j] - 0.04, "**", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#0B3C5D")
        if p_ssc_tgf[j] is not None and p_ssc_tgf[j] < 0.07:
            ax.text(x[j] + 1.5 * w, v_ssc_tgf[j] - 0.04, f"p={p_ssc_tgf[j]:.2f}", ha="center", va="top", fontsize=6.4, color="#7E2A02")

    p_ra_els = same_org["RA_RTX_W12_vs_RA_TCZ_W12"]["Immunofibroblast_ELS_niche"]["mwu_exact_p"]
    c_ra_els = same_org["RA_RTX_W12_vs_RA_TCZ_W12"]["Immunofibroblast_ELS_niche"]["cliffs_delta"]
    ax.text(
        0.50,
        0.02,
        f"RA Synovium (GPL570) RTX vs TCZ ELS dissociation: MWU p={p_ra_els:.4f} (Cliff's delta={c_ra_els:+.2f})\n*TNFSF13B/BAFF absent on GPL571 (GSE55036); RA TCZ spares FAP (+0.28, ns) while suppressing all 3 circuits",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9F9", edgecolor="#BDC3C7", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(sub_lbls, fontsize=7.5)
    ax.set_ylim(-2.15, 0.72)
    ax.set_ylabel(r"Exploratory Sub-Circuit Shift ($\Delta Z$)", fontsize=9.0)
    ax.set_title("D. Exploratory ELS Sub-Circuit Shifts (Migration, Adhesion, Survival, FAP)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper right", ncol=2, fontsize=6.8, framealpha=0.90)
    ax.grid(True, axis="y", alpha=0.22, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Disease-Agnostic State-Space Geometry & ELS Sub-Circuit Decomposition Across pSS, RA, and SSc", fontsize=12.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], w_pad=2.4, h_pad=2.6)
    fig.savefig(out_png, dpi=240)
    plt.close(fig)


def main():
    prev02 = json.load(open(os.path.join(RESULTS_DIR, "02_cross_organ_replication_summary.json"), encoding="utf-8"))
    records, raw_cache = build_unified_trajectories()
    cohort_order, cohort_summaries, cos6, cos3, key_pair_tests = analyze_state_space_vectors(records)
    same_org = analyze_same_organ_comparisons(records, raw_cache)
    baseline_eval = analyze_baseline_and_dedup_pca(records)
    ident_eval = analyze_strict_nested_identifiability(raw_cache)

    out_summary = {
        "n_total_paired_trajectories": len(records),
        "cohort_vector_summaries": cohort_summaries,
        "cosine_similarity_6d": cos6,
        "cosine_similarity_3d": cos3,
        "key_pair_alignment_tests": key_pair_tests,
        "same_organ_comparisons": same_org,
        "baseline_and_dedup_pca_analysis": baseline_eval,
        "strict_nested_lopocv_identifiability": ident_eval,
    }

    out_json = os.path.join(RESULTS_DIR, "03_disease_agnostic_state_space.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2, ensure_ascii=False)

    out_csv = os.path.join(RESULTS_DIR, "03_unified_patient_state_space.csv")
    fields = ["cohort_id", "disease", "organ", "drug", "interval", "patient_id", "subgroup", "S_B_vs_Fib_t0"]
    for m in CORE_SIX:
        fields.extend([f"{m}_t0", f"{m}_t1", f"{m}_dz"])
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {
                "cohort_id": r["cohort_id"],
                "disease": r["disease"],
                "organ": r["organ"],
                "drug": r["drug"],
                "interval": r["interval"],
                "patient_id": r["patient_id"],
                "subgroup": r["subgroup"],
                "S_B_vs_Fib_t0": round(r["t0"]["CD20_Bcell_target"] - r["t0"]["Fibrosis_ECM_pure"], 4),
            }
            for m in CORE_SIX:
                row[f"{m}_t0"] = round(r["t0"][m], 4)
                row[f"{m}_t1"] = round(r["t1"][m], 4)
                row[f"{m}_dz"] = round(r["dz"][m], 4)
            w.writerow(row)

    g_45, by_45 = raw_cache["GSE45867"]
    tcz_pids = sorted([p for p, d in by_45["Tocilizumab"].items() if "W0" in d and "W12" in d], key=lambda x: int(x[3:]))
    tcz_b = [by_45["Tocilizumab"][p]["W0"] for p in tcz_pids]
    tcz_p = [by_45["Tocilizumab"][p]["W12"] for p in tcz_pids]
    ra_tcz_sub = rep.compute_els_subcircuits(g_45, tcz_b, tcz_p, z_base_idx=tcz_b)["subcircuits"]

    out_png = os.path.join(FIGURES_DIR, "Figure2_DiseaseAgnostic_StateSpace.png")
    plot_state_space_figure(records, cos6, same_org, prev02, ra_tcz_sub, out_png)

    print("=== KEY PAIRWISE COSINE ALIGNMENT (6D / 3D, ORIENTATION-CORRECTED) ===")
    for k, v in key_pair_tests.items():
        if "paired_perm_p_two_sided_6d" in v:
            print(f"  {k:44s} | n={v['n_common_patients']} | cos6={v['cosine_6d']:+.4f} (paired p={v['paired_perm_p_two_sided_6d']:.5f})")
        else:
            print(f"  {k:44s} | cos6={v['cosine_6d']:+.4f} (p={v['perm_p_two_sided_6d']:.5f}) | cos3={v['cosine_3d']:+.4f} (p={v['perm_p_two_sided_3d']:.5f})")

    print("\n=== SAME-ORGAN RA RTX vs TCZ (GPL570, W12) ===")
    for m in CORE_SIX:
        x = same_org["RA_RTX_W12_vs_RA_TCZ_W12"][m]
        print(f"  {m:28s} | RTX={x['arm_a_mean_dz']:+.3f} vs TCZ={x['arm_b_mean_dz']:+.3f} | MWU p={x['mwu_exact_p']:.5f} (q={x['bh_fdr_q']:.4f}) | Cliff={x['cliffs_delta']:+.3f}")

    print("\n=== DEDUPLICATED UNSUPERVISED PCA (1 PATIENT = 1 TRAJECTORY) ===")
    for k, v in baseline_eval["unsupervised_pca_dedup"].items():
        print(f"  {k:30s} (n={v['n_unique_patients']}) | var={v['explained_variance_ratio']} | PC2={v['pc2_loadings']}")

    print("\n=== STRICT NESTED-Z LOPOCV: 2-TP vs 4-TP (ridge=2.0) ===")
    for cid, d in ident_eval["two_timepoint_nested_lopocv"].items():
        r_c = d["canonical3_CD20_ELS_Fib"]["ridge_2.0"]
        r_i = d["ifn3_IFN_ELS_Fib"]["ridge_2.0"]
        print(f"  2-TP {cid:15s} (n={d['n_pairs']:2d}) | Can3 R2={r_c['r2_vs_mean']:+.4f} (drift={r_c['skill_vs_drift']:+.4f}) | IFN3 R2={r_i['r2_vs_mean']:+.4f}")
    f4 = ident_eval["four_timepoint_ssc_nested_lopocv"]
    r_c4 = f4["canonical3_CD20_ELS_Fib"]["ridge_2.0"]
    r_i4 = f4["ifn3_IFN_ELS_Fib"]["ridge_2.0"]
    print(f"  4-TP SSc GSE55036    (tr={r_c4['n_transitions']:2d}) | Can3 R2={r_c4['r2_vs_mean']:+.4f} (pers={r_c4['skill_vs_persistence']:+.4f}, drift={r_c4['skill_vs_drift']:+.4f}) | IFN3 R2={r_i4['r2_vs_mean']:+.4f}")
    print("Saved:", out_json, out_csv, out_png)


if __name__ == "__main__":
    main()
