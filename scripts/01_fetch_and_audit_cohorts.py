import csv
import gzip
import json
import os
import re
import subprocess
import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
for d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    os.makedirs(d, exist_ok=True)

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


def download_file(url, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 500:
        return True
    tmp_path = dest_path + ".tmp"
    cmd = ["curl.exe", "-4", "-L", "--fail", "--silent", "--show-error", "--max-time", "180", "-o", tmp_path, url]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 100:
        os.replace(tmp_path, dest_path)
        return True
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return False


def gpl_ftp_prefix(gpl_id):
    digits = re.sub(r"\D", "", gpl_id)
    if len(digits) <= 3:
        return "GPLnnn"
    return "GPL" + digits[:-3] + "nnn"


def fetch_gpl_annotation(gpl_id):
    annot_gz = os.path.join(DATA_DIR, f"{gpl_id}.annot.gz")
    prefix = gpl_ftp_prefix(gpl_id)
    url_annot = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl_id}/annot/{gpl_id}.annot.gz"
    if download_file(url_annot, annot_gz):
        return ("annot_gz", annot_gz)

    soft_txt = os.path.join(DATA_DIR, f"{gpl_id}_full.txt")
    url_soft = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl_id}&targ=self&form=text&view=full"
    if download_file(url_soft, soft_txt):
        return ("soft_txt", soft_txt)

    return (None, None)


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


def parse_gpl_probe_map(kind, path):
    opener = gzip.open if kind == "annot_gz" else open
    probe_to_sym = {}
    in_table = False
    header = []
    sym_col = -1
    id_col = 0
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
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
                if sym_col < 0:
                    for idx, h in enumerate(low):
                        if "symbol" in h:
                            sym_col = idx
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
    return probe_to_sym, header, (header[sym_col] if 0 <= sym_col < len(header) else "")


def parse_series_matrix(gz_path):
    meta = {
        "accessions": [],
        "titles": [],
        "sources": [],
        "platforms": [],
        "characteristics_rows": [],
    }
    probes = []
    vals = []
    in_table = False
    table_header = []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.rstrip("\r\n")
            if ls.startswith("!Sample_geo_accession"):
                meta["accessions"] = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_title"):
                meta["titles"] = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_source_name_ch1"):
                meta["sources"] = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_platform_id"):
                meta["platforms"] = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_characteristics_ch1"):
                meta["characteristics_rows"].append([x.strip('"') for x in ls.split("\t")[1:]])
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
                    pid = parts[0].strip('"')
                    probes.append(pid)
                    row_v = []
                    for v in parts[1:]:
                        vs = v.strip('"').strip()
                        try:
                            row_v.append(float(vs))
                        except ValueError:
                            row_v.append(np.nan)
                    vals.append(row_v)
    mat = np.array(vals, dtype=float) if vals else np.empty((0, 0), dtype=float)
    return meta, probes, mat


def audit_r4ra_sdrf(sdrf_path):
    with open(sdrf_path, "r", encoding="utf-8", errors="ignore") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    cols = list(rows[0].keys()) if rows else []
    interesting = [c for c in cols if any(k in c.lower() for k in ["source", "individual", "patient", "visit", "time", "treat", "drug", "arm", "response", "pathotype", "ena_run", "run", "assay"])]
    sample_preview = [{c: r.get(c, "") for c in interesting[:12]} for r in rows[:5]]
    uniq_counts = {}
    for c in interesting:
        vals = sorted(set(r.get(c, "") for r in rows if r.get(c, "") != ""))
        uniq_counts[c] = {"n_unique": len(vals), "examples": vals[:8]}
    return {
        "n_rows": len(rows),
        "n_cols": len(cols),
        "selected_cols": interesting,
        "unique_summary": uniq_counts,
        "preview_rows": sample_preview,
    }


def main():
    targets = [
        ("GSE24742", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE24nnn/GSE24742/matrix/GSE24742_series_matrix.txt.gz"),
        ("GSE32413", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE32nnn/GSE32413/matrix/GSE32413_series_matrix.txt.gz"),
        ("GSE55036", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE55nnn/GSE55036/matrix/GSE55036_series_matrix.txt.gz"),
    ]
    summary = {"geo_cohorts": {}, "r4ra_emtab11611": {}}

    gpl_cache = {}
    for gse, url in targets:
        gz_path = os.path.join(DATA_DIR, f"{gse}_series_matrix.txt.gz")
        ok = download_file(url, gz_path)
        if not ok:
            summary["geo_cohorts"][gse] = {"download_ok": False}
            continue
        meta, probes, mat = parse_series_matrix(gz_path)
        gpls = sorted(set(meta["platforms"]))
        gpl_id = gpls[0] if gpls else ""
        if gpl_id and gpl_id not in gpl_cache:
            kind, apath = fetch_gpl_annotation(gpl_id)
            if kind:
                pmap, ghead, scol = parse_gpl_probe_map(kind, apath)
                gpl_cache[gpl_id] = {"kind": kind, "path": apath, "sym_col": scol, "map": pmap}
            else:
                gpl_cache[gpl_id] = {"kind": None, "path": None, "sym_col": "", "map": {}}

        pmap = gpl_cache.get(gpl_id, {}).get("map", {})
        present_genes = set(pmap[p] for p in probes if p in pmap)
        mod_cov = {}
        for mname, mgenes in MODULES.items():
            found = [g for g in mgenes if g in present_genes]
            missing = [g for g in mgenes if g not in present_genes]
            mod_cov[mname] = {"found": len(found), "total": len(mgenes), "missing": missing}

        fin = mat[np.isfinite(mat)]
        val_stats = {
            "min": round(float(np.min(fin)), 4) if len(fin) else None,
            "p05": round(float(np.percentile(fin, 5)), 4) if len(fin) else None,
            "median": round(float(np.median(fin)), 4) if len(fin) else None,
            "p95": round(float(np.percentile(fin, 95)), 4) if len(fin) else None,
            "max": round(float(np.max(fin)), 4) if len(fin) else None,
            "n_nan": int(np.sum(~np.isfinite(mat))),
        }

        sample_preview = []
        n_s = len(meta["accessions"])
        for i in range(min(15, n_s)):
            sample_preview.append({
                "gsm": meta["accessions"][i],
                "title": meta["titles"][i] if i < len(meta["titles"]) else "",
                "source": meta["sources"][i] if i < len(meta["sources"]) else "",
                "chars": [row[i] for row in meta["characteristics_rows"] if i < len(row)],
            })

        char_keys = []
        for row in meta["characteristics_rows"]:
            keys = sorted(set(x.split(":")[0].strip() for x in row if ":" in x))
            uniq_vals = sorted(set(row))
            char_keys.append({"keys": keys, "n_unique": len(uniq_vals), "examples": uniq_vals[:10]})

        summary["geo_cohorts"][gse] = {
            "download_ok": True,
            "n_samples": n_s,
            "n_probes": len(probes),
            "platform_ids": gpls,
            "gpl_annot_kind": gpl_cache.get(gpl_id, {}).get("kind"),
            "gpl_sym_col": gpl_cache.get(gpl_id, {}).get("sym_col"),
            "n_mapped_probes": int(sum(1 for p in probes if p in pmap)),
            "n_unique_genes": len(present_genes),
            "expr_stats": val_stats,
            "module_coverage": mod_cov,
            "char_rows_summary": char_keys,
            "sample_preview": sample_preview,
        }

    sdrf_path = os.path.join(DATA_DIR, "E-MTAB-11611.sdrf.txt")
    sdrf_ok = download_file("https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/611/E-MTAB-11611/Files/E-MTAB-11611.sdrf.txt", sdrf_path)
    if sdrf_ok:
        summary["r4ra_emtab11611"] = audit_r4ra_sdrf(sdrf_path)
    else:
        summary["r4ra_emtab11611"] = {"download_ok": False}

    out_json = os.path.join(RESULTS_DIR, "01_cohort_audit_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    for gse, info in summary["geo_cohorts"].items():
        if not info.get("download_ok"):
            print(gse, "DOWNLOAD FAILED")
            continue
        core_cov = {k: f"{info['module_coverage'][k]['found']}/{info['module_coverage'][k]['total']}" for k in ["CD20_Bcell_target", "Plasma_cell_longlived", "IFN_core", "Immunofibroblast_ELS_niche", "Fibrosis_ECM_pure", "Apoptosis_Damage_pure"]}
        print(f"=== {gse} | n_samples={info['n_samples']} | GPL={info['platform_ids']} ({info['gpl_annot_kind']}:{info['gpl_sym_col']}) | genes={info['n_unique_genes']} | expr={info['expr_stats']} ===")
        print("  Core module coverage:", core_cov)
        for ci, cr in enumerate(info["char_rows_summary"]):
            print(f"  char_row[{ci}]: keys={cr['keys']} n_uniq={cr['n_unique']} ex={cr['examples'][:5]}")
        for sp in info["sample_preview"][:6]:
            print("  sample:", sp)

    r4 = summary["r4ra_emtab11611"]
    print(f"=== E-MTAB-11611 (R4RA) | rows={r4.get('n_rows')} cols={r4.get('n_cols')} ===")
    for k, v in r4.get("unique_summary", {}).items():
        print(f"  {k}: n_uniq={v['n_unique']} ex={v['examples'][:5]}")
    print("Saved audit JSON ->", out_json)


if __name__ == "__main__":
    main()
