import gzip
import json
import os
import re
import subprocess
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TARGETS = {
    "GSE45867": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE45nnn/GSE45867/matrix/GSE45867_series_matrix.txt.gz",
    "GSE16879": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE16nnn/GSE16879/matrix/GSE16879_series_matrix.txt.gz",
    "GSE73661": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE73nnn/GSE73661/matrix/GSE73661_series_matrix.txt.gz",
    "GSE11903": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE11nnn/GSE11903/matrix/GSE11903_series_matrix.txt.gz",
    "GSE127797": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE127nnn/GSE127797/matrix/GSE127797_series_matrix.txt.gz",
}


def download_file(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return True
    res = subprocess.run(["curl.exe", "-4", "-fSL", "--max-time", "120", url, "-o", dst], capture_output=True, text=True)
    return res.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 100


def ensure_gpl_annot(gpl_id):
    dst = os.path.join(DATA_DIR, f"{gpl_id}.annot.gz")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return dst
    num = gpl_id.replace("GPL", "")
    prefix = f"GPL{num[:-3]}nnn" if len(num) > 3 else "GPLnnn"
    url_annot = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl_id}/annot/{gpl_id}.annot.gz"
    if download_file(url_annot, dst):
        return dst
    dst_soft = os.path.join(DATA_DIR, f"{gpl_id}_family.soft.gz")
    url_soft = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl_id}/soft/{gpl_id}_family.soft.gz"
    if download_file(url_soft, dst_soft):
        return dst_soft
    return ""


def audit_series_matrix(gse_id, gz_path):
    acc, tit, src, plat, chars = [], [], [], [], []
    series_title = ""
    probes, vals = [], []
    in_tab = False
    hdr = False
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.rstrip("\r\n")
            if ls.startswith("!Series_title"):
                series_title = ls.split("\t", 1)[1].strip('"')
            elif ls.startswith("!Sample_geo_accession"):
                acc = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_title"):
                tit = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_source_name_ch1"):
                src = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_platform_id"):
                plat = [x.strip('"') for x in ls.split("\t")[1:]]
            elif ls.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in ls.split("\t")[1:]])
            elif ls.startswith("!series_matrix_table_begin"):
                in_tab = True
                continue
            elif ls.startswith("!series_matrix_table_end"):
                break
            elif in_tab:
                parts = ls.split("\t")
                if not hdr:
                    hdr = True
                    continue
                if len(probes) < 5000:
                    probes.append(parts[0].strip('"'))
                    row_v = []
                    for v in parts[1:]:
                        vs = v.strip('"').strip()
                        try:
                            row_v.append(float(vs))
                        except ValueError:
                            row_v.append(np.nan)
                    vals.append(row_v)

    arr = np.array(vals, dtype=float) if vals else np.array([])
    fin = arr[np.isfinite(arr)] if arr.size else np.array([])
    gpl_set = sorted(set(plat))
    gpl_files = {}
    for g in gpl_set:
        gpl_files[g] = ensure_gpl_annot(g)

    char_keys = []
    for row in chars:
        uniq = sorted(set(x for x in row if x))
        char_keys.append({"n_unique": len(uniq), "examples": uniq[:8]})

    sample_previews = []
    for i in range(min(12, len(acc))):
        sample_previews.append({
            "gsm": acc[i],
            "title": tit[i] if i < len(tit) else "",
            "source": src[i] if i < len(src) else "",
            "chars": [r[i] for r in chars if i < len(r)],
        })

    return {
        "gse_id": gse_id,
        "series_title": series_title,
        "n_samples": len(acc),
        "platforms": gpl_set,
        "gpl_files": gpl_files,
        "n_preview_rows": len(probes),
        "val_min": round(float(np.min(fin)), 4) if fin.size else None,
        "val_median": round(float(np.median(fin)), 4) if fin.size else None,
        "val_max": round(float(np.max(fin)), 4) if fin.size else None,
        "nan_frac_preview": round(float(np.mean(~np.isfinite(arr))), 5) if arr.size else None,
        "char_rows_summary": char_keys,
        "sample_previews": sample_previews,
    }


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    audit = {}
    for gse_id, url in TARGETS.items():
        dst = os.path.join(DATA_DIR, f"{gse_id}_series_matrix.txt.gz")
        ok = download_file(url, dst)
        if not ok:
            audit[gse_id] = {"error": "download_failed"}
            continue
        info = audit_series_matrix(gse_id, dst)
        audit[gse_id] = info
        print(f"=== {gse_id}: n={info['n_samples']} | GPL={info['platforms']} | min={info['val_min']} med={info['val_median']} max={info['val_max']} ===")
        print("  Title:", info["series_title"])
        print("  GPL files:", info["gpl_files"])
        for cr in info["char_rows_summary"]:
            print("  Char:", cr["n_unique"], cr["examples"][:5])
        for sp in info["sample_previews"][:4]:
            print("  Sample:", sp["gsm"], "|", sp["title"], "|", sp["source"])

    out_json = os.path.join(RESULTS_DIR, "04_expansion_cohort_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
