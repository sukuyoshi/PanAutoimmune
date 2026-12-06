import importlib
import json
import math
import os
import re
import sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

sys.path.insert(0, SCRIPT_DIR)
rep = importlib.import_module("02_cross_organ_rituximab_replication")
s03 = importlib.import_module("03_disease_agnostic_state_space")
CORE_SIX = rep.CORE_SIX
MODULES = rep.MODULES

EPITHELIUM_CORE = ["EPCAM", "CDH1", "CLDN1", "VIL1", "KRT8", "KRT18", "MUC2", "TJP1"]
PANFIB_STROMAL_HK = ["PDGFRA", "DCN", "LUM", "VIM", "COL6A1", "COL6A2", "THY1"]
COMP_EXTRA_GENES = set(EPITHELIUM_CORE + PANFIB_STROMAL_HK)


def calc_s_immune_vs_scar(mod_z, idx):
    return float(
        0.5 * (mod_z["CD20_Bcell_target"][idx] + mod_z["Plasma_cell_longlived"][idx])
        - 0.5 * (mod_z["Fibrosis_ECM_pure"][idx] + mod_z["Apoptosis_Damage_pure"][idx])
    )


def analyze_gse45867_ra_tcz_mtx():
    samples, gene_expr = rep.load_geo_gene_matrix("GSE45867", apply_log2=False)
    by_arm_pat = {"Tocilizumab": {}, "Methotrexate": {}}
    for s in samples:
        m = re.match(r"^Synovial tissue\s+(prior|after)\s+to\s+(Tocilizumab|Methotrexate)\s+therapy,\s+repl\s+(\d+)$", s["title"].strip(), re.I)
        if not m:
            continue
        tp = "W0" if m.group(1).lower() == "prior" else "W12"
        arm = "Tocilizumab" if m.group(2).lower().startswith("toc") else "Methotrexate"
        pid = f"{arm[:3].upper()}{m.group(3)}"
        das = float("nan")
        for c in s["chars"]:
            if "das" in c.lower():
                try:
                    das = float(c.split(":", 1)[1].strip())
                except ValueError:
                    pass
        entry = by_arm_pat[arm].setdefault(pid, {})
        entry[tp] = s["idx"]
        entry[f"das_{tp}"] = das

    out = {}
    for arm in ("Tocilizumab", "Methotrexate"):
        pids = sorted([p for p, d in by_arm_pat[arm].items() if "W0" in d and "W12" in d], key=lambda x: int(x[3:]))
        base_idx = [by_arm_pat[arm][p]["W0"] for p in pids]
        post_idx = [by_arm_pat[arm][p]["W12"] for p in pids]
        mod_z, mod_l = rep.compute_module_scores(gene_expr, base_idx)
        paired = {}
        das_corr = {}
        d_das = np.array([by_arm_pat[arm][p]["das_W12"] - by_arm_pat[arm][p]["das_W0"] for p in pids], dtype=float)
        resp_flags = [by_arm_pat[arm][p]["das_W0"] - by_arm_pat[arm][p]["das_W12"] > 1.2 for p in pids]
        for mn in MODULES.keys():
            dz = np.array([float(mod_z[mn][by_arm_pat[arm][p]["W12"]] - mod_z[mn][by_arm_pat[arm][p]["W0"]]) for p in pids], dtype=float)
            dl = np.array([float(mod_l[mn][by_arm_pat[arm][p]["W12"]] - mod_l[mn][by_arm_pat[arm][p]["W0"]]) for p in pids], dtype=float)
            paired[mn] = rep.paired_stats(dz, dl)
            if mn in CORE_SIX:
                rho, pv = stats.spearmanr(dz, d_das)
                das_corr[mn] = {"spearman_dz_vs_dDAS28": round(float(rho), 4), "p": round(float(pv), 5)}
        rep.add_within_arm_fdr(paired)

        b_fib = np.array([float(mod_z["Fibrosis_ECM_pure"][by_arm_pat[arm][p]["W0"]]) for p in pids], dtype=float)
        t_fib = np.array([float(mod_z["Fibrosis_ECM_pure"][by_arm_pat[arm][p]["W12"]]) for p in pids], dtype=float)
        old_r, old_p = stats.spearmanr(0.5 * (b_fib + t_fib), t_fib - b_fib)

        s_vals = np.array([calc_s_immune_vs_scar(mod_z, by_arm_pat[arm][p]["W0"]) for p in pids], dtype=float)
        s_rho, s_p = stats.spearmanr(s_vals, d_das)
        els_sub = rep.compute_els_subcircuits(gene_expr, base_idx, post_idx, z_base_idx=base_idx)

        out[arm] = {
            "cohort": "GSE45867",
            "disease": "RA",
            "organ": "Synovium",
            "drug": f"{arm} (W0->W12)",
            "n_pairs": len(pids),
            "mean_das_W0": round(float(np.mean([by_arm_pat[arm][p]["das_W0"] for p in pids])), 3),
            "mean_das_W12": round(float(np.mean([by_arm_pat[arm][p]["das_W12"] for p in pids])), 3),
            "n_das_drop_gt_1_2": int(sum(resp_flags)),
            "paired_W0_to_W12": paired,
            "els_subcircuit_decomposition": els_sub,
            "delta_vs_dDAS28": das_corr,
            "baseline_S_Immune_vs_Scar_vs_dDAS28": {"spearman_rho": round(float(s_rho), 4), "p": round(float(s_p), 5)},
            "oldham_fibrosis": {"rho": round(float(old_r), 4), "p": round(float(old_p), 5)},
        }
    return out


def compute_composition_check(gene_expr, base_all_idx, b_sub_idx, a_sub_idx, ctrl_idx):
    comp_mods = {
        "Epithelium_core": EPITHELIUM_CORE,
        "PanFib_Stromal_HK": PANFIB_STROMAL_HK,
        "Fibrosis_ECM_pure": MODULES["Fibrosis_ECM_pure"],
    }
    mz, ml = rep.compute_module_scores(gene_expr, base_all_idx, module_dict=comp_mods)
    res = {"n_controls": len(ctrl_idx), "modules": {}}
    for mn in ("Epithelium_core", "PanFib_Stromal_HK", "Fibrosis_ECM_pure"):
        vb = mz[mn][b_sub_idx]
        va = mz[mn][a_sub_idx]
        vc = mz[mn][ctrl_idx]
        dz = va - vb
        p_dz = float(stats.wilcoxon(dz, method="exact").pvalue) if len(dz) >= 2 else float("nan")
        _, p_bc = rep.compute_auroc(vb, vc)
        _, p_ac = rep.compute_auroc(va, vc)
        res["modules"][mn] = {
            "base_mean_z": round(float(np.mean(vb)), 4),
            "post_mean_z": round(float(np.mean(va)), 4),
            "mean_dz": round(float(np.mean(dz)), 4),
            "wilcoxon_p_dz": round(p_dz, 5),
            "healthy_ctrl_mean_z": round(float(np.mean(vc)), 4),
            "base_vs_ctrl_mwu_p": round(float(p_bc), 5),
            "post_vs_ctrl_mwu_p": round(float(p_ac), 5),
        }
    ecm_b = ml["Fibrosis_ECM_pure"][b_sub_idx]
    ecm_a = ml["Fibrosis_ECM_pure"][a_sub_idx]
    hk_b = ml["PanFib_Stromal_HK"][b_sub_idx]
    hk_a = ml["PanFib_Stromal_HK"][a_sub_idx]
    ratio_shift = (ecm_a - hk_a) - (ecm_b - hk_b)
    p_rat = float(stats.wilcoxon(ratio_shift, method="exact").pvalue) if len(ratio_shift) >= 2 else float("nan")
    res["ecm_minus_panfib_hk_log2_shift"] = {
        "mean_delta_log2_ratio": round(float(np.mean(ratio_shift)), 4),
        "wilcoxon_p": round(p_rat, 5),
    }
    return res


def analyze_gse16879_ibd_ifx():
    samples, gene_expr = rep.load_geo_gene_matrix("GSE16879", apply_log2=True, extra_genes=COMP_EXTRA_GENES)
    by_grp = {"UC_Colon": {}, "CD_Colon": {}, "CD_Ileum": {}}
    ctrl_by_tis = {"Colon": [], "Ileum": []}
    for s in samples:
        dis, tis, resp = "", "", ""
        for c in s["chars"]:
            cl = c.lower()
            if cl.startswith("disease:"):
                dis = c.split(":", 1)[1].strip()
            elif cl.startswith("tissue:"):
                tis = c.split(":", 1)[1].strip()
            elif cl.startswith("response to infliximab:"):
                resp = c.split(":", 1)[1].strip()
        if dis.lower() == "control":
            if tis in ctrl_by_tis:
                ctrl_by_tis[tis].append(s["idx"])
            continue
        m = re.match(r"^([A-Za-z0-9]+)_(beforeT|afterT)$", s["title"].strip())
        if not m:
            continue
        pid, tp = m.group(1), m.group(2)
        gkey = f"{dis}_{tis}"
        if gkey not in by_grp:
            continue
        entry = by_grp[gkey].setdefault(pid, {"resp": resp})
        entry[tp] = s["idx"]

    out = {}
    for gkey, pmap in by_grp.items():
        tis = "Colon" if "Colon" in gkey else "Ileum"
        ctrl_idx = ctrl_by_tis[tis]
        pids = sorted([p for p, d in pmap.items() if "beforeT" in d and "afterT" in d])
        base_idx = [pmap[p]["beforeT"] for p in pids]
        mod_z, mod_l = rep.compute_module_scores(gene_expr, base_idx)
        resp_pids = [p for p in pids if pmap[p]["resp"] == "Yes"]
        nonr_pids = [p for p in pids if pmap[p]["resp"] == "No"]
        paired_all, paired_r, paired_nr, diff_r_vs_nr, base_auc = {}, {}, {}, {}, {}
        for mn in CORE_SIX + ["Myofibroblast_Scar", "I_reg_tolerance"]:
            dz_all = [float(mod_z[mn][pmap[p]["afterT"]] - mod_z[mn][pmap[p]["beforeT"]]) for p in pids]
            dl_all = [float(mod_l[mn][pmap[p]["afterT"]] - mod_l[mn][pmap[p]["beforeT"]]) for p in pids]
            paired_all[mn] = rep.paired_stats(dz_all, dl_all)

            dz_r = [float(mod_z[mn][pmap[p]["afterT"]] - mod_z[mn][pmap[p]["beforeT"]]) for p in resp_pids]
            dl_r = [float(mod_l[mn][pmap[p]["afterT"]] - mod_l[mn][pmap[p]["beforeT"]]) for p in resp_pids]
            paired_r[mn] = rep.paired_stats(dz_r, dl_r)

            dz_nr = [float(mod_z[mn][pmap[p]["afterT"]] - mod_z[mn][pmap[p]["beforeT"]]) for p in nonr_pids]
            dl_nr = [float(mod_l[mn][pmap[p]["afterT"]] - mod_l[mn][pmap[p]["beforeT"]]) for p in nonr_pids]
            paired_nr[mn] = rep.paired_stats(dz_nr, dl_nr)

            auc_d, p_d = rep.compute_auroc(dz_r, dz_nr)
            diff_r_vs_nr[mn] = {
                "resp_mean_dz": round(float(np.mean(dz_r)), 4) if dz_r else None,
                "nonresp_mean_dz": round(float(np.mean(dz_nr)), 4) if dz_nr else None,
                "mwu_exact_p": None if math.isnan(p_d) else round(p_d, 5),
            }
            b_r = [float(mod_z[mn][pmap[p]["beforeT"]]) for p in resp_pids]
            b_nr = [float(mod_z[mn][pmap[p]["beforeT"]]) for p in nonr_pids]
            auc_b, p_b = rep.compute_auroc(b_r, b_nr)
            base_auc[mn] = {
                "auroc_higher_predicts_resp": None if math.isnan(auc_b) else round(auc_b, 4),
                "mwu_exact_p": None if math.isnan(p_b) else round(p_b, 5),
            }
        rep.add_within_arm_fdr(paired_r)
        rep.add_within_arm_fdr(paired_nr)

        s_r = [calc_s_immune_vs_scar(mod_z, pmap[p]["beforeT"]) for p in resp_pids]
        s_nr = [calc_s_immune_vs_scar(mod_z, pmap[p]["beforeT"]) for p in nonr_pids]
        s_auc, s_p = rep.compute_auroc(s_r, s_nr)

        comp_resp = compute_composition_check(
            gene_expr,
            base_idx,
            [pmap[p]["beforeT"] for p in resp_pids],
            [pmap[p]["afterT"] for p in resp_pids],
            ctrl_idx,
        )

        out[gkey] = {
            "cohort": "GSE16879",
            "disease_organ": gkey,
            "drug": "Infliximab (Anti-TNF, W0->W4-6)",
            "n_pairs": len(pids),
            "n_responders": len(resp_pids),
            "n_nonresponders": len(nonr_pids),
            "paired_all": paired_all,
            "paired_responders": paired_r,
            "paired_nonresponders": paired_nr,
            "delta_resp_vs_nonresp": diff_r_vs_nr,
            "baseline_resp_prediction": base_auc,
            "baseline_S_Immune_vs_Scar": {"auroc": round(float(s_auc), 4), "mwu_exact_p": round(float(s_p), 5)},
            "mucosal_composition_and_healthy_ctrl_responders": comp_resp,
        }
    return out


def analyze_gse73661_uc_vdz():
    samples, gene_expr = rep.load_geo_gene_matrix("GSE73661", apply_log2=False, extra_genes=COMP_EXTRA_GENES)
    by_pat = {}
    co_idx = []
    for s in samples:
        pid, wk, arm, mayo = "", "", "", ""
        for c in s["chars"]:
            cl = c.lower()
            if cl.startswith("study individual number:"):
                pid = c.split(":", 1)[1].strip()
            elif cl.startswith("week (w):"):
                wk = c.split(":", 1)[1].strip()
            elif cl.startswith("induction therapy_maintenance therapy:"):
                arm = c.split(":", 1)[1].strip()
            elif cl.startswith("mayo endoscopic subscore:"):
                mayo = c.split(":", 1)[1].strip()
        if arm == "CO":
            co_idx.append(s["idx"])
            continue
        if not pid:
            continue
        drug_grp = "VDZ" if arm.startswith("vdz") else ("IFX" if arm == "IFX" else "PBO")
        entry = by_pat.setdefault((drug_grp, pid), {"arm_detail": arm, "tp": {}})
        entry["tp"][wk] = {"idx": s["idx"], "mayo": mayo}

    out = {}
    for drug_grp, target_wks in (("VDZ", ["W6", "W52"]), ("IFX", ["W4_W6"]), ("PBO", ["W6"])):
        b_pids = sorted([pid for (dg, pid), d in by_pat.items() if dg == drug_grp and "W0" in d["tp"]])
        if len(b_pids) < 2:
            continue
        base_idx = [by_pat[(drug_grp, pid)]["tp"]["W0"]["idx"] for pid in b_pids]
        mod_z, mod_l = rep.compute_module_scores(gene_expr, base_idx)
        arm_res = {"n_baseline": len(b_pids), "intervals": {}}
        for wk in target_wks:
            pids_w = [pid for pid in b_pids if wk in by_pat[(drug_grp, pid)]["tp"]]
            if len(pids_w) < 2:
                continue
            healed, not_healed = [], []
            for pid in pids_w:
                try:
                    mv = int(by_pat[(drug_grp, pid)]["tp"][wk]["mayo"])
                    if mv <= 1:
                        healed.append(pid)
                    else:
                        not_healed.append(pid)
                except ValueError:
                    pass
            m_all, m_h, m_nh, diff_h = {}, {}, {}, {}
            for mn in CORE_SIX + ["Myofibroblast_Scar"]:
                dz = [float(mod_z[mn][by_pat[(drug_grp, p)]["tp"][wk]["idx"]] - mod_z[mn][by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]]) for p in pids_w]
                dl = [float(mod_l[mn][by_pat[(drug_grp, p)]["tp"][wk]["idx"]] - mod_l[mn][by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]]) for p in pids_w]
                m_all[mn] = rep.paired_stats(dz, dl)
                if len(healed) >= 2 and len(not_healed) >= 2:
                    dz_h = [float(mod_z[mn][by_pat[(drug_grp, p)]["tp"][wk]["idx"]] - mod_z[mn][by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]]) for p in healed]
                    dl_h = [float(mod_l[mn][by_pat[(drug_grp, p)]["tp"][wk]["idx"]] - mod_l[mn][by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]]) for p in healed]
                    dz_nh = [float(mod_z[mn][by_pat[(drug_grp, p)]["tp"][wk]["idx"]] - mod_z[mn][by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]]) for p in not_healed]
                    dl_nh = [float(mod_l[mn][by_pat[(drug_grp, p)]["tp"][wk]["idx"]] - mod_l[mn][by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]]) for p in not_healed]
                    m_h[mn] = rep.paired_stats(dz_h, dl_h)
                    m_nh[mn] = rep.paired_stats(dz_nh, dl_nh)
                    _, p_mwu = rep.compute_auroc(dz_h, dz_nh)
                    diff_h[mn] = {
                        "healed_mean_dz": round(float(np.mean(dz_h)), 4),
                        "not_healed_mean_dz": round(float(np.mean(dz_nh)), 4),
                        "mwu_exact_p": round(p_mwu, 5),
                    }
            if m_h:
                rep.add_within_arm_fdr(m_h)
                rep.add_within_arm_fdr(m_nh)

            iv_obj = {
                "n_pairs": len(pids_w),
                "n_healed_mayo01": len(healed),
                "n_not_healed_mayo23": len(not_healed),
                "paired_all": m_all,
                "paired_healed": m_h,
                "paired_not_healed": m_nh,
                "delta_healed_vs_not": diff_h,
            }
            if drug_grp == "VDZ" and wk == "W52" and len(healed) >= 2 and len(not_healed) >= 2:
                sh = [calc_s_immune_vs_scar(mod_z, by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]) for p in healed]
                snh = [calc_s_immune_vs_scar(mod_z, by_pat[(drug_grp, p)]["tp"]["W0"]["idx"]) for p in not_healed]
                s_auc, s_p = rep.compute_auroc(sh, snh)
                iv_obj["baseline_S_Immune_vs_Scar"] = {"auroc": round(float(s_auc), 4), "mwu_exact_p": round(float(s_p), 5)}
                iv_obj["mucosal_composition_and_healthy_ctrl_healed"] = compute_composition_check(
                    gene_expr,
                    base_idx,
                    [by_pat[(drug_grp, p)]["tp"]["W0"]["idx"] for p in healed],
                    [by_pat[(drug_grp, p)]["tp"]["W52"]["idx"] for p in healed],
                    co_idx,
                )
            arm_res["intervals"][f"W0_to_{wk}"] = iv_obj
        out[drug_grp] = arm_res
    return out


def analyze_gse11903_psoriasis_5tp():
    samples, gene_expr = rep.load_geo_gene_matrix("GSE11903", apply_log2=False)
    by_pat = {}
    for s in samples:
        pid, tm, grp, cond = "", "", "", ""
        for c in s["chars"]:
            if c.startswith("Patient:"):
                pid = c.split(":", 1)[1].strip()
            elif c.startswith("Time:"):
                tm = c.split(":", 1)[1].strip()
            elif c.startswith("Group:"):
                grp = c.split(":", 1)[1].strip()
            elif c.startswith("Condition:"):
                cond = c.split(":", 1)[1].strip()
        if not pid:
            continue
        tmap = {"0": "W0", "1 week": "W1", "2 weeks": "W2", "4 weeks": "W4", "12 weeks": "W12"}
        tk = "NL" if cond == "non-lesional" else tmap.get(tm, "")
        if not tk:
            continue
        entry = by_pat.setdefault(pid, {"group": grp, "tp": {}})
        entry["tp"][tk] = s["idx"]

    pids = sorted([p for p, d in by_pat.items() if "W0" in d["tp"]])
    base_idx = [by_pat[p]["tp"]["W0"] for p in pids]
    mod_z, mod_l = rep.compute_module_scores(gene_expr, base_idx)

    resp_p = [p for p in pids if by_pat[p]["group"] == "responder"]
    nonr_p = [p for p in pids if by_pat[p]["group"] == "non-responder"]

    traj_summary = {}
    for wk in ("W0", "W1", "W2", "W4", "W12", "NL"):
        wk_res = {}
        for mn in CORE_SIX:
            vals_all = [float(mod_z[mn][by_pat[p]["tp"][wk]]) for p in pids if wk in by_pat[p]["tp"]]
            vals_r = [float(mod_z[mn][by_pat[p]["tp"][wk]]) for p in resp_p if wk in by_pat[p]["tp"]]
            vals_nr = [float(mod_z[mn][by_pat[p]["tp"][wk]]) for p in nonr_p if wk in by_pat[p]["tp"]]
            wk_res[mn] = {
                "mean_z_all": round(float(np.mean(vals_all)), 4),
                "mean_z_resp": round(float(np.mean(vals_r)), 4),
                "sem_z_resp": round(float(np.std(vals_r, ddof=1) / math.sqrt(len(vals_r))), 4) if len(vals_r) > 1 else 0.0,
                "mean_z_nonresp": round(float(np.mean(vals_nr)), 4),
                "sem_z_nonresp": round(float(np.std(vals_nr, ddof=1) / math.sqrt(len(vals_nr))), 4) if len(vals_nr) > 1 else 0.0,
            }
        traj_summary[wk] = wk_res

    paired_w12_all, paired_w12_r, paired_w12_nr, diff_w12 = {}, {}, {}, {}
    for mn in CORE_SIX + ["Myofibroblast_Scar"]:
        p12 = [p for p in pids if "W12" in by_pat[p]["tp"]]
        r12 = [p for p in resp_p if "W12" in by_pat[p]["tp"]]
        nr12 = [p for p in nonr_p if "W12" in by_pat[p]["tp"]]
        dz_a = [float(mod_z[mn][by_pat[p]["tp"]["W12"]] - mod_z[mn][by_pat[p]["tp"]["W0"]]) for p in p12]
        dl_a = [float(mod_l[mn][by_pat[p]["tp"]["W12"]] - mod_l[mn][by_pat[p]["tp"]["W0"]]) for p in p12]
        paired_w12_all[mn] = rep.paired_stats(dz_a, dl_a)
        dz_r = [float(mod_z[mn][by_pat[p]["tp"]["W12"]] - mod_z[mn][by_pat[p]["tp"]["W0"]]) for p in r12]
        dl_r = [float(mod_l[mn][by_pat[p]["tp"]["W12"]] - mod_l[mn][by_pat[p]["tp"]["W0"]]) for p in r12]
        paired_w12_r[mn] = rep.paired_stats(dz_r, dl_r)
        dz_nr = [float(mod_z[mn][by_pat[p]["tp"]["W12"]] - mod_z[mn][by_pat[p]["tp"]["W0"]]) for p in nr12]
        dl_nr = [float(mod_l[mn][by_pat[p]["tp"]["W12"]] - mod_l[mn][by_pat[p]["tp"]["W0"]]) for p in nr12]
        paired_w12_nr[mn] = rep.paired_stats(dz_nr, dl_nr)
        _, pmwu = rep.compute_auroc(dz_r, dz_nr)
        diff_w12[mn] = {"resp_mean_dz": round(float(np.mean(dz_r)), 4), "nonresp_mean_dz": round(float(np.mean(dz_nr)), 4), "mwu_exact_p": round(pmwu, 5)}
    rep.add_within_arm_fdr(paired_w12_r)
    rep.add_within_arm_fdr(paired_w12_nr)

    by_pat_flat = {p: by_pat[p]["tp"] for p in pids}
    step_pairs = [("W0", "W1", 1.0), ("W1", "W2", 1.0), ("W2", "W4", 2.0), ("W4", "W12", 8.0)]
    nested_can3 = s03.eval_nested_multi_tp_lopocv(gene_expr, by_pat_flat, pids, step_pairs, s03.CANONICAL_THREE)
    nested_ifn3 = s03.eval_nested_multi_tp_lopocv(gene_expr, by_pat_flat, pids, step_pairs, s03.IFN_THREE)

    return {
        "cohort": "GSE11903",
        "disease": "Psoriasis",
        "organ": "Skin_Epidermal_NonFibrotic",
        "drug": "Etanercept (Anti-TNF, 5 timepoints W0->W12)",
        "n_patients": len(pids),
        "n_responders": len(resp_p),
        "n_nonresponders": len(nonr_p),
        "trajectories_by_week": traj_summary,
        "paired_W0_to_W12_all": paired_w12_all,
        "paired_W0_to_W12_resp": paired_w12_r,
        "paired_W0_to_W12_nonresp": paired_w12_nr,
        "delta_W12_resp_vs_nonresp": diff_w12,
        "strict_nested_5tp_lopocv": {
            "canonical3_CD20_ELS_Fib": nested_can3,
            "ifn3_IFN_ELS_Fib": nested_ifn3,
        },
    }


def compute_global_bh_fdr(prev02, ra_ext, ibd_ifx, uc_vdz, pso):
    arm_list = [
        ("pSS Salivary | Anti-CD20 W48 (n=5)", prev02["PSS_TRACTISS_W48_ref"], "tractiss"),
        (f"RA Synovium | Anti-CD20 W12 (n={prev02['GSE24742']['n_paired_patients']})", prev02["GSE24742"]["paired_W0_to_W12"], "std"),
        (f"RA Synovium | Anti-IL6R TCZ W12 (n={ra_ext['Tocilizumab']['n_pairs']})", ra_ext["Tocilizumab"]["paired_W0_to_W12"], "std"),
        (f"RA Synovium | MTX W12 (n={ra_ext['Methotrexate']['n_pairs']})", ra_ext["Methotrexate"]["paired_W0_to_W12"], "std"),
        (f"SSc Skin FA | Anti-CD20 6M (n={prev02['GSE32413']['n_paired_forearm']})", prev02["GSE32413"]["paired_FA_BASE_to_6MOS"], "std"),
        (f"SSc Skin | Anti-TGF-$\\beta$ W24 (n={prev02['GSE55036']['longitudinal']['W0_to_W24']['n_pairs']})", prev02["GSE55036"]["longitudinal"]["W0_to_W24"]["modules"], "std"),
        (f"Psoriasis Skin | Anti-TNF W12 Resp (n={pso['n_responders']})", pso["paired_W0_to_W12_resp"], "std"),
        (f"Psoriasis Skin | Anti-TNF W12 NonR (n={pso['n_nonresponders']})", pso["paired_W0_to_W12_nonresp"], "std"),
        (f"UC Colon | Anti-TNF W4-6 Resp (n={ibd_ifx['UC_Colon']['n_responders']})", ibd_ifx["UC_Colon"]["paired_responders"], "std"),
        (f"UC Colon | Anti-TNF W4-6 NonR (n={ibd_ifx['UC_Colon']['n_nonresponders']})", ibd_ifx["UC_Colon"]["paired_nonresponders"], "std"),
        (f"CD Colon | Anti-TNF W4-6 Resp (n={ibd_ifx['CD_Colon']['n_responders']})", ibd_ifx["CD_Colon"]["paired_responders"], "std"),
        (f"CD Colon | Anti-TNF W4-6 NonR (n={ibd_ifx['CD_Colon']['n_nonresponders']})", ibd_ifx["CD_Colon"]["paired_nonresponders"], "std"),
        (f"CD Ileum | Anti-TNF W4-6 Resp (n={ibd_ifx['CD_Ileum']['n_responders']})", ibd_ifx["CD_Ileum"]["paired_responders"], "std"),
        (f"CD Ileum | Anti-TNF W4-6 NonR (n={ibd_ifx['CD_Ileum']['n_nonresponders']})", ibd_ifx["CD_Ileum"]["paired_nonresponders"], "std"),
        (f"UC Colon | Anti-$\\alpha_4\\beta_7$ VDZ W52 Healed (n={uc_vdz['VDZ']['intervals']['W0_to_W52']['n_healed_mayo01']})", uc_vdz["VDZ"]["intervals"]["W0_to_W52"]["paired_healed"], "std"),
        (f"UC Colon | Anti-$\\alpha_4\\beta_7$ VDZ W52 NotHealed (n={uc_vdz['VDZ']['intervals']['W0_to_W52']['n_not_healed_mayo23']})", uc_vdz["VDZ"]["intervals"]["W0_to_W52"]["paired_not_healed"], "std"),
    ]
    flat_p = []
    for _, dct, mode in arm_list:
        for mn in CORE_SIX:
            if mode == "tractiss":
                flat_p.append(float(dct[mn]["mwu_exact_p"]))
            else:
                pv = dct[mn].get("wilcoxon_p_z")
                flat_p.append(1.0 if pv is None else float(pv))
    flat_q = rep.bh_fdr(flat_p)
    q_grid = np.array(flat_q, dtype=float).reshape((len(arm_list), len(CORE_SIX)))
    table = []
    idx = 0
    for r_i, (lbl, dct, mode) in enumerate(arm_list):
        for c_j, mn in enumerate(CORE_SIX):
            dz = float(dct[mn]["rtx_mean_dz"]) if mode == "tractiss" else float(dct[mn]["mean_dz"])
            table.append({
                "arm": lbl,
                "module": mn,
                "mean_dz": round(dz, 4),
                "p_nominal": round(flat_p[idx], 5),
                "q_global_bh96": flat_q[idx],
            })
            idx += 1
    return arm_list, q_grid, table


def plot_applicability_figure(prev02, prev03, ra_ext, ibd_ifx, uc_vdz, pso, arm_list, q_grid, out_png):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "BIZ UDGothic", "Yu Gothic"]
    plt.rcParams["axes.unicode_minus"] = False

    mod_labels = ["CD20\nB-Cell", "Plasma\nCell", "Type I\nIFN", "ELS\nNiche", "Apoptosis\nDamage", "ECM\nFibrosis"]
    mat_dz = np.zeros((len(arm_list), len(CORE_SIX)), dtype=float)
    mat_p = np.ones((len(arm_list), len(CORE_SIX)), dtype=float)

    for i, (_, d, mode) in enumerate(arm_list):
        for j, mn in enumerate(CORE_SIX):
            if mode == "tractiss":
                mat_dz[i, j] = float(d[mn]["rtx_mean_dz"])
                mat_p[i, j] = float(d[mn]["mwu_exact_p"])
            else:
                mat_dz[i, j] = float(d[mn]["mean_dz"])
                pv = d[mn].get("wilcoxon_p_z")
                mat_p[i, j] = float(pv) if pv is not None else 1.0

    fig = plt.figure(figsize=(15.8, 11.2), dpi=240)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.30, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.35)

    ax_hm = fig.add_subplot(gs[:, 0])
    im = ax_hm.imshow(mat_dz, cmap="RdBu_r", vmin=-1.35, vmax=1.35, aspect="auto")
    ax_hm.set_xticks(np.arange(len(CORE_SIX)))
    ax_hm.set_xticklabels(mod_labels, fontsize=8.4, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(arm_list)))
    ax_hm.set_yticklabels([r[0] for r in arm_list], fontsize=7.6)

    for sep_y in (0.5, 3.5, 5.5, 7.5):
        ax_hm.axhline(sep_y, color="#222222", linewidth=1.2)

    for i in range(len(arm_list)):
        for j in range(len(CORE_SIX)):
            val = mat_dz[i, j]
            pv = mat_p[i, j]
            qv = q_grid[i, j]
            st = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
            tc = "#FFFFFF" if abs(val) > 0.72 else "#111111"
            ax_hm.text(j, i, f"{val:+.2f}{st}", ha="center", va="center", fontsize=7.3, color=tc, fontweight="bold" if st else "normal")
            if qv < 0.05:
                rect = Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, edgecolor="#111111", linewidth=1.45, zorder=5)
                ax_hm.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.036, pad=0.03)
    cbar.set_label(r"Longitudinal Module Shift (Mean $\Delta Z$)", fontsize=8.4)
    ax_hm.set_title("A. Pan-Organ, 5-Disease x 6-Drug Longitudinal Shift Atlas\n(*p<0.05, **p<0.01, ***p<0.001; black box = global BH-FDR q<0.05 across 96 tests)", fontsize=9.6, fontweight="bold", pad=10)

    ax_ra = fig.add_subplot(gs[0, 1])
    x = np.arange(len(CORE_SIX))
    w = 0.26
    ra_rtx = [prev02["GSE24742"]["paired_W0_to_W12"][m]["mean_dz"] for m in CORE_SIX]
    ra_tcz = [ra_ext["Tocilizumab"]["paired_W0_to_W12"][m]["mean_dz"] for m in CORE_SIX]
    ra_mtx = [ra_ext["Methotrexate"]["paired_W0_to_W12"][m]["mean_dz"] for m in CORE_SIX]
    ax_ra.axhline(0.0, color="#333333", lw=0.9, ls="--")
    ax_ra.bar(x - w, ra_rtx, width=w, color="#1B6B52", alpha=0.84, edgecolor="#222222", lw=0.6, label="Anti-CD20 RTX (GSE24742, n=12)")
    ax_ra.bar(x, ra_tcz, width=w, color="#7B2CBF", alpha=0.84, edgecolor="#222222", lw=0.6, label="Anti-IL6R TCZ (GSE45867, n=12)")
    ax_ra.bar(x + w, ra_mtx, width=w, color="#D97706", alpha=0.84, edgecolor="#222222", lw=0.6, label="MTX (GSE45867, n=8)")
    for j, m in enumerate(CORE_SIX):
        p_tcz = ra_ext["Tocilizumab"]["paired_W0_to_W12"][m]["wilcoxon_p_z"]
        if p_tcz is not None and p_tcz < 0.05:
            st = "**" if p_tcz < 0.01 else "*"
            ax_ra.text(j, ra_tcz[j] - 0.05, st, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#5A189A")

    p_els_diff = prev03["same_organ_comparisons"]["RA_RTX_W12_vs_RA_TCZ_W12"]["Immunofibroblast_ELS_niche"]["mwu_exact_p"]
    ax_ra.plot([3 - w, 3 - w, 3, 3], [0.16, 0.24, 0.24, 0.16], color="#9E1B1B", lw=1.1)
    ax_ra.text(3 - 0.5 * w, 0.27, f"RTX vs TCZ\nMWU p={p_els_diff:.3f}*", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9E1B1B")

    ax_ra.set_xticks(x)
    ax_ra.set_xticklabels(mod_labels, fontsize=7.8)
    ax_ra.set_ylim(-1.25, 0.72)
    ax_ra.set_ylabel(r"Mean $\Delta Z$ (W0 $\to$ W12)", fontsize=8.5)
    ax_ra.set_title("B. Same-Organ 3-Drug Dissociation in RA Synovium (GPL570, W12)", fontsize=9.6, fontweight="bold", pad=8)
    ax_ra.legend(loc="upper left", fontsize=7.0, framealpha=0.92)
    ax_ra.grid(True, axis="y", alpha=0.22, lw=0.5)
    ax_ra.spines["top"].set_visible(False)
    ax_ra.spines["right"].set_visible(False)

    ax_p = fig.add_subplot(gs[1, 1])
    wks = ["W0", "W1", "W2", "W4", "W12", "NL"]
    x_wk = np.arange(len(wks))
    traj = pso["trajectories_by_week"]
    plot_specs = [
        ("IFN_core", "Type I IFN (Resp, n=11)", "#0B3C5D", "-", "o", "resp"),
        ("IFN_core", "Type I IFN (NonR, n=4)", "#0B3C5D", "--", "x", "nonresp"),
        ("Immunofibroblast_ELS_niche", "ELS Niche (Resp, n=11)", "#D95F02", "-", "s", "resp"),
        ("Fibrosis_ECM_pure", "ECM Fibrosis (Resp, n=11)", "#1B6B52", "-", "^", "resp"),
    ]
    for mn, lbl, col, ls, mk, grp in plot_specs:
        ys = [traj[w][mn][f"mean_z_{grp}"] for w in wks[:5]]
        se = [traj[w][mn][f"sem_z_{grp}"] for w in wks[:5]]
        ax_p.errorbar(x_wk[:5], ys, yerr=se, color=col, linestyle=ls, marker=mk, markersize=5.5, linewidth=1.9, capsize=3, label=lbl)
        nl_y = traj["NL"][mn][f"mean_z_{grp}"]
        nl_se = traj["NL"][mn][f"sem_z_{grp}"]
        ax_p.errorbar([5], [nl_y], yerr=[nl_se], color=col, marker=mk, markersize=6.0, markerfacecolor="white", markeredgewidth=1.4, capsize=3)
    ax_p.axvline(4.5, color="#888888", lw=0.9, ls=":")
    ax_p.axhline(0.0, color="#555555", lw=0.8, ls=":")
    ax_p.set_xticks(x_wk)
    ax_p.set_xticklabels(["W0", "W1", "W2", "W4", "W12", "Non-Les.\n(Healthy)"], fontsize=8.0)
    ax_p.set_xlabel("Serial Biopsy Timepoint (Etanercept Anti-TNF)", fontsize=8.5)
    ax_p.set_ylabel("Module Score (Z vs Baseline)", fontsize=8.5)

    r2_5tp = pso["strict_nested_5tp_lopocv"]["ifn3_IFN_ELS_Fib"]["ridge_2.0"]["r2_vs_mean"]
    r2_4tp = prev03["strict_nested_lopocv_identifiability"]["four_timepoint_ssc_nested_lopocv"]["canonical3_CD20_ELS_Fib"]["ridge_2.0"]["r2_vs_mean"]
    ax_p.set_title(f"C. 5-Timepoint Non-Fibrotic Control (GSE11903) & Nested LOPOCV\n4-TP SSc $R^2$={r2_4tp:+.2f} (Can3) | 5-TP Psoriasis $R^2$={r2_5tp:+.2f} (IFN/ELS/Fib)", fontsize=9.3, fontweight="bold", pad=8)
    ax_p.legend(loc="lower left", fontsize=7.0, framealpha=0.90)
    ax_p.grid(True, alpha=0.22, lw=0.5)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)

    fig.suptitle("Pan-Organ Domain of Applicability, Compositional Controls, and Identifiability Boundaries Across 5 Autoimmune Diseases", fontsize=12.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.91, bottom=0.06)
    fig.savefig(out_png, dpi=240)
    plt.close(fig)


def main():
    prev02 = json.load(open(os.path.join(RESULTS_DIR, "02_cross_organ_replication_summary.json"), encoding="utf-8"))
    prev03 = json.load(open(os.path.join(RESULTS_DIR, "03_disease_agnostic_state_space.json"), encoding="utf-8"))
    ra_ext = analyze_gse45867_ra_tcz_mtx()
    ibd_ifx = analyze_gse16879_ibd_ifx()
    uc_vdz = analyze_gse73661_uc_vdz()
    pso = analyze_gse11903_psoriasis_5tp()

    arm_list, q_grid, fdr_table = compute_global_bh_fdr(prev02, ra_ext, ibd_ifx, uc_vdz, pso)

    summary = {
        "GSE45867_RA_TCZ_MTX": ra_ext,
        "GSE16879_IBD_IFX": ibd_ifx,
        "GSE73661_UC_VDZ_IFX_PBO": uc_vdz,
        "GSE11903_Psoriasis_Etanercept_5TP": pso,
        "global_bh_fdr_96_tests": fdr_table,
    }
    out_json = os.path.join(RESULTS_DIR, "05_pan_organ_applicability_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    out_png = os.path.join(FIGURES_DIR, "Figure3_PanOrgan_Applicability_Boundaries.png")
    plot_applicability_figure(prev02, prev03, ra_ext, ibd_ifx, uc_vdz, pso, arm_list, q_grid, out_png)

    print("=== 1. RA TCZ ELS SUB-CIRCUIT DECOMPOSITION (GSE45867, n=12) ===")
    for sk, sv in ra_ext["Tocilizumab"]["els_subcircuit_decomposition"]["subcircuits"].items():
        print(f"  {sk:22s} | dZ={sv['mean_dz']:+.3f} (p={sv['wilcoxon_p_z']})")

    print("\n=== 2. IBD HEALTHY CONTROL & STROMAL COMPOSITION CHECK ===")
    for gk in ("CD_Colon", "UC_Colon", "CD_Ileum"):
        cc = ibd_ifx[gk]["mucosal_composition_and_healthy_ctrl_responders"]
        print(f"  [GSE16879 {gk} Resp vs Healthy n={cc['n_controls']}]")
        for m in ("Epithelium_core", "PanFib_Stromal_HK", "Fibrosis_ECM_pure"):
            d = cc["modules"][m]
            print(f"    {m:20s}: base={d['base_mean_z']:+.3f} -> post={d['post_mean_z']:+.3f} (dZ={d['mean_dz']:+.3f}, p={d['wilcoxon_p_dz']}) | Ctrl={d['healthy_ctrl_mean_z']:+.3f} (base vs ctrl p={d['base_vs_ctrl_mwu_p']})")
        print(f"    ECM-PanFibHK log2 shift: {cc['ecm_minus_panfib_hk_log2_shift']}")
    cc_v = uc_vdz["VDZ"]["intervals"]["W0_to_W52"]["mucosal_composition_and_healthy_ctrl_healed"]
    print(f"  [GSE73661 UC VDZ W52 Healed vs Healthy CO n={cc_v['n_controls']}]")
    for m in ("Epithelium_core", "PanFib_Stromal_HK", "Fibrosis_ECM_pure"):
        d = cc_v["modules"][m]
        print(f"    {m:20s}: W0={d['base_mean_z']:+.3f} -> W52={d['post_mean_z']:+.3f} (dZ={d['mean_dz']:+.3f}, p={d['wilcoxon_p_dz']}) | CO={d['healthy_ctrl_mean_z']:+.3f} (W0 vs CO p={d['base_vs_ctrl_mwu_p']})")
    print(f"    ECM-PanFibHK log2 shift: {cc_v['ecm_minus_panfib_hk_log2_shift']}")

    print("\n=== 3. STRICT NESTED-Z 5-TP PSORIASIS LOPOCV (ridge=2.0) ===")
    for ax_k in ("canonical3_CD20_ELS_Fib", "ifn3_IFN_ELS_Fib"):
        d = pso["strict_nested_5tp_lopocv"][ax_k]["ridge_2.0"]
        print(f"  {ax_k:26s}: R2={d['r2_vs_mean']:+.4f}, skill_pers={d['skill_vs_persistence']:+.4f}, skill_drift={d['skill_vs_drift']:+.4f}")

    print("\n=== 4. GLOBAL BH-FDR < 0.05 PASSES (across 96 tests) ===")
    for row in fdr_table:
        if row["q_global_bh96"] < 0.05:
            print(f"  {row['arm']:52s} | {row['module']:26s} | dZ={row['mean_dz']:+.3f} | p={row['p_nominal']:.5f} | q={row['q_global_bh96']:.4f}")
    print("Saved:", out_json, out_png)


if __name__ == "__main__":
    main()
