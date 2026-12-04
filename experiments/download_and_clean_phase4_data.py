"""Phase 4 (Section 4.1): Fresh Official Data Download, SHA-256 Provenance, and Zero-Leakage Cleaning.

Downloads raw official data directly via IPv4 curl from:
  - World Bank WDI API v2 (harmonized annual US & China SNA macro series)
  - FRED (US native monthly/quarterly series + OECD/IMF/BIS China series)
  - BIS SDMX REST API v2 (official US & China central bank policy rates WS_CBPOL)

Data-handling safeguards:
  1. ZERO hardcoded values and ZERO artificial constant filling of missing observations.
  2. ZERO two-sided annual-to-quarterly interpolation (annual series remain strictly annual).
  3. Monthly CPI YoY computed on a complete monthly calendar reindex BEFORE dropping NaNs.
  4. Strict separation of Investment/GDP share, Real Investment YoY growth, and Private Credit/GDP.
  5. Generates data/raw/SHA256SUMS.txt, data/DATA_PROVENANCE.md, and clean CSVs in data/processed/.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_download(url: str, dest: str, timeout: int = 25) -> dict:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = ["curl", "-4", "-fsSL", "--max-time", str(timeout), "-o", dest, url]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {"ok": False, "url": url, "timestamp_utc": ts, "error": res.stderr.strip()}
    size = os.path.getsize(dest)
    digest = sha256_file(dest)
    return {"ok": True, "url": url, "timestamp_utc": ts, "bytes": size, "sha256": digest}


def load_fred_csv(path: str) -> pd.Series:
    df = pd.read_csv(path)
    date_col, val_col = df.columns[0], df.columns[1]
    s = pd.to_numeric(df[val_col], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s.name = val_col
    return s.sort_index()


def monthly_index_yoy_safe(s: pd.Series) -> pd.Series:
    """Compute exact 12-month YoY % change on a complete monthly grid BEFORE dropping NaNs."""
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    s_aligned = s.reindex(full_idx)
    yoy = (s_aligned / s_aligned.shift(12) - 1.0) * 100.0
    return yoy


def quarterly_index_yoy_safe(s: pd.Series) -> pd.Series:
    """Compute exact 4-quarter YoY % change on a complete quarterly grid BEFORE dropping NaNs."""
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="QS")
    s_aligned = s.reindex(full_idx)
    yoy = (s_aligned / s_aligned.shift(4) - 1.0) * 100.0
    return yoy


def main():
    print("=" * 78)
    print("PHASE 4 (SECTION 4.1): OFFICIAL DATA ACQUISITION & ZERO-LEAKAGE CLEANING")
    print("=" * 78)

    manifest = []

    # 1. Download World Bank WDI harmonized annual US & China indicators
    wb_specs = [
        ("NY.GNS.ICTR.ZS", "Gross savings (% of GDP)", "Annual", "% of GDP"),
        ("NE.GDI.FTOT.ZS", "Gross fixed capital formation (% of GDP)", "Annual", "% of GDP"),
        ("NE.GDI.TOTL.ZS", "Gross capital formation (% of GDP)", "Annual", "% of GDP"),
        ("NE.GDI.FTOT.KD.ZG", "Gross fixed capital formation (annual % real growth)", "Annual", "% YoY"),
        ("FP.CPI.TOTL.ZG", "Inflation, consumer prices (annual %)", "Annual", "% YoY"),
        ("FR.INR.RINR", "Real interest rate (%)", "Annual", "% p.a."),
        ("FR.INR.LEND", "Lending interest rate (%)", "Annual", "% p.a."),
        ("FS.AST.PRVT.GD.ZS", "Domestic credit to private sector (% of GDP)", "Annual", "% of GDP"),
        ("NY.GDP.MKTP.KD.ZG", "GDP growth (annual %)", "Annual", "% YoY"),
    ]
    print("\n[1/4] Downloading World Bank WDI API v2 (USA & CHN)...")
    wb_records = {"USA": {}, "CHN": {}}
    for code, desc, freq, unit in wb_specs:
        url = f"https://api.worldbank.org/v2/country/USA;CHN/indicator/{code}?format=json&per_page=300"
        dest = os.path.join(RAW_DIR, f"WB_{code}.json")
        info = curl_download(url, dest)
        if not info["ok"]:
            raise RuntimeError(f"Failed World Bank {code}: {info['error']}")
        with open(dest, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = payload[1] or []
        for row in rows:
            iso = row["countryiso3code"]
            yr = int(row["date"])
            if iso in wb_records and row["value"] is not None:
                wb_records[iso].setdefault(code, {})[yr] = float(row["value"])
        us_yrs = sorted(wb_records["USA"].get(code, {}).keys())
        cn_yrs = sorted(wb_records["CHN"].get(code, {}).keys())
        info.update({
            "source": "World Bank WDI API v2",
            "series_id": code,
            "description": desc,
            "frequency": freq,
            "unit": unit,
            "file": f"data/raw/WB_{code}.json",
            "usa_range": f"{us_yrs[0]}-{us_yrs[-1]} (n={len(us_yrs)})" if us_yrs else "NONE",
            "chn_range": f"{cn_yrs[0]}-{cn_yrs[-1]} (n={len(cn_yrs)})" if cn_yrs else "NONE",
        })
        manifest.append(info)
        print(f"  OK WB {code:18s} | USA={info['usa_range']:19s} | CHN={info['chn_range']}")

    # 2. Download FRED official CSV series (US + China)
    fred_specs = [
        # US native series
        ("FEDFUNDS", "US Effective Federal Funds Rate", "Monthly", "% p.a.", "USA"),
        ("GS10", "US 10-Year Treasury Constant Maturity Rate", "Monthly", "% p.a.", "USA"),
        ("CPIAUCSL", "US CPI-U All Items (Seasonally Adjusted, Index 1982-84=100)", "Monthly", "Index", "USA"),
        ("PCEPILFE", "US Core PCE Price Index (SA, Index 2017=100)", "Monthly", "Index", "USA"),
        ("GPDIC1", "US Real Gross Private Domestic Investment (SAAR, Bil. Chained 2017$)", "Quarterly", "Bil. 2017$", "USA"),
        ("GDPC1", "US Real Gross Domestic Product (SAAR, Bil. Chained 2017$)", "Quarterly", "Bil. 2017$", "USA"),
        ("PSAVERT", "US Personal Saving Rate (% of Disposable Personal Income)", "Monthly", "% of DPI", "USA"),
        ("QUSPAM770A", "BIS Total Credit to Private Non-Financial Sector: US (% of GDP)", "Quarterly", "% of GDP", "USA"),
        # China native series (OECD/IMF/BIS hosted on FRED)
        ("INTDSRCNM193N", "IMF Interest Rates, Discount Rate for China", "Monthly", "% p.a.", "CHN"),
        ("IRSTCI01CNM156N", "OECD Immediate / Interbank Rate (<24h) for China", "Monthly", "% p.a.", "CHN"),
        ("CPALTT01CNM659N", "OECD Consumer Price Index Total All Items for China (YoY %)", "Monthly", "% YoY", "CHN"),
        ("CHNCPIALLMINMEI", "OECD Consumer Price Index All Items for China (Index 2015=100)", "Monthly", "Index", "CHN"),
        ("QCNPAM770A", "BIS Total Credit to Private Non-Financial Sector: China (% of GDP)", "Quarterly", "% of GDP", "CHN"),
        ("CHNGDPNQDSMEI", "OECD Nominal Quarterly GDP for China (SA, National Currency)", "Quarterly", "CNY", "CHN"),
    ]
    print("\n[2/4] Downloading FRED official CSVs (IPv4)...")
    fred_series = {}
    for sid, desc, freq, unit, ctry in fred_specs:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        dest = os.path.join(RAW_DIR, f"FRED_{sid}.csv")
        info = curl_download(url, dest)
        if not info["ok"]:
            print(f"  WARN FRED {sid} failed: {info['error']}")
            info.update({"source": "FRED", "series_id": sid, "description": desc, "frequency": freq, "unit": unit, "country": ctry})
            manifest.append(info)
            continue
        s = load_fred_csv(dest)
        s_valid = s.dropna()
        n_miss = int(s.isna().sum())
        fred_series[sid] = s
        info.update({
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "series_id": sid,
            "country": ctry,
            "description": desc,
            "frequency": freq,
            "unit": unit,
            "file": f"data/raw/FRED_{sid}.csv",
            "date_range": f"{s_valid.index.min().strftime('%Y-%m-%d')} to {s_valid.index.max().strftime('%Y-%m-%d')}",
            "n_valid": int(len(s_valid)),
            "n_missing": n_miss,
        })
        manifest.append(info)
        print(f"  OK FRED {sid:16s} | {info['date_range']} | valid={len(s_valid):4d}, miss={n_miss:2d}")

    # 3. Download BIS official Central Bank Policy Rates (US & China, monthly)
    print("\n[3/4] Downloading BIS SDMX API v2 Central Bank Policy Rates (US & CN)...")
    bis_url = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M.US+CN?format=csv"
    bis_dest = os.path.join(RAW_DIR, "BIS_WS_CBPOL_US_CN.csv")
    bis_info = curl_download(bis_url, bis_dest)
    if not bis_info["ok"]:
        raise RuntimeError(f"Failed BIS WS_CBPOL: {bis_info['error']}")
    bis_df = pd.read_csv(bis_dest)
    bis_cn = bis_df[bis_df["REF_AREA"] == "CN"].copy()
    bis_us = bis_df[bis_df["REF_AREA"] == "US"].copy()
    bis_cn_s = pd.Series(
        pd.to_numeric(bis_cn["OBS_VALUE"], errors="coerce").values,
        index=pd.to_datetime(bis_cn["TIME_PERIOD"] + "-01"),
        name="BIS_CBPOL_CN",
    ).sort_index()
    bis_us_s = pd.Series(
        pd.to_numeric(bis_us["OBS_VALUE"], errors="coerce").values,
        index=pd.to_datetime(bis_us["TIME_PERIOD"] + "-01"),
        name="BIS_CBPOL_US",
    ).sort_index()
    bis_info.update({
        "source": "BIS SDMX REST API v2 (WS_CBPOL)",
        "series_id": "WS_CBPOL/M.US+CN",
        "description": "Official Central Bank Policy Rates (Fed Funds Target / PBOC 1Y Lending & LPR)",
        "frequency": "Monthly",
        "unit": "% p.a.",
        "file": "data/raw/BIS_WS_CBPOL_US_CN.csv",
        "usa_range": f"{bis_us_s.dropna().index.min().strftime('%Y-%m')} to {bis_us_s.dropna().index.max().strftime('%Y-%m')} (n={bis_us_s.notna().sum()})",
        "chn_range": f"{bis_cn_s.dropna().index.min().strftime('%Y-%m')} to {bis_cn_s.dropna().index.max().strftime('%Y-%m')} (n={bis_cn_s.notna().sum()})",
    })
    manifest.append(bis_info)
    print(f"  OK BIS WS_CBPOL | USA={bis_info['usa_range']} | CHN={bis_info['chn_range']}")

    # 4. Build CLEAN, ZERO-LEAKAGE processed datasets
    print("\n[4/4] Building harmonized annual & native quarterly datasets (ZERO look-ahead interpolation)...")

    # 4A: Harmonized Annual US vs China WDI Panel (1960-2025, missing stays NaN!)
    all_yrs = sorted(set().union(*[set(wb_records[c][k].keys()) for c in ["USA", "CHN"] for k in wb_records[c]]))
    ann_rows = []
    for yr in all_yrs:
        for iso in ["USA", "CHN"]:
            row = {"year": yr, "country": iso}
            for code, *_ in wb_specs:
                row[code] = wb_records[iso].get(code, {}).get(yr, np.nan)
            ann_rows.append(row)
    ann_df = pd.DataFrame(ann_rows)
    ann_path = os.path.join(PROC_DIR, "us_china_annual_wdi_harmonized.csv")
    ann_df.to_csv(ann_path, index=False)

    # 4B: US Native Quarterly Clean Dataset
    cpi_us_yoy_m = monthly_index_yoy_safe(fred_series["CPIAUCSL"])
    pce_us_yoy_m = monthly_index_yoy_safe(fred_series["PCEPILFE"])
    # Verify any missing monthly CPI creates NaN rather than shifting 12 months!
    cpi_miss_dates = fred_series["CPIAUCSL"][fred_series["CPIAUCSL"].isna()].index.strftime("%Y-%m").tolist()
    print(f"  CPIAUCSL completeness check: missing monthly dates={cpi_miss_dates} (handled on complete calendar grid before pct_change!)")

    us_q = pd.DataFrame({
        "fedfunds": fred_series["FEDFUNDS"].resample("QS").mean(),
        "gs10": fred_series["GS10"].resample("QS").mean(),
        "cpi_yoy_pct": cpi_us_yoy_m.resample("QS").mean(),
        "core_pce_yoy_pct": pce_us_yoy_m.resample("QS").mean(),
        "real_inv_yoy_pct": quarterly_index_yoy_safe(fred_series["GPDIC1"]),
        "real_inv_share_gdp_pct": (fred_series["GPDIC1"] / fred_series["GDPC1"]) * 100.0,
        "real_gdp_yoy_pct": quarterly_index_yoy_safe(fred_series["GDPC1"]),
        "personal_saving_rate_dpi_pct": fred_series["PSAVERT"].resample("QS").mean(),
        "bis_priv_credit_gdp_pct": fred_series["QUSPAM770A"].resample("QS").mean(),
    })
    us_q["real_fedfunds_pct"] = us_q["fedfunds"] - us_q["cpi_yoy_pct"]
    us_q["bis_priv_credit_gdp_d4"] = us_q["bis_priv_credit_gdp_pct"] - us_q["bis_priv_credit_gdp_pct"].shift(4)
    us_q.index.name = "date"
    us_q_path = os.path.join(PROC_DIR, "us_quarterly_macro_clean.csv")
    us_q.to_csv(us_q_path)

    # 4C: China Native Quarterly Clean Dataset (STRICTLY ZERO annual-to-quarterly interpolation!)
    cn_cpi_idx_yoy_m = monthly_index_yoy_safe(fred_series["CHNCPIALLMINMEI"])
    cn_q = pd.DataFrame({
        "bis_policy_rate_pct": bis_cn_s.resample("QS").mean(),
        "imf_discount_rate_pct": fred_series["INTDSRCNM193N"].resample("QS").mean(),
        "interbank_rate_pct": fred_series["IRSTCI01CNM156N"].resample("QS").mean(),
        "cpi_yoy_oecd_pct": fred_series["CPALTT01CNM659N"].resample("QS").mean(),
        "cpi_yoy_idx_pct": cn_cpi_idx_yoy_m.resample("QS").mean(),
        "bis_priv_credit_gdp_pct": fred_series["QCNPAM770A"].resample("QS").mean(),
        "nom_gdp_yoy_pct": quarterly_index_yoy_safe(fred_series["CHNGDPNQDSMEI"]),
    })
    cn_q["real_policy_rate_pct"] = cn_q["bis_policy_rate_pct"] - cn_q["cpi_yoy_oecd_pct"]
    cn_q["bis_priv_credit_gdp_d4"] = cn_q["bis_priv_credit_gdp_pct"] - cn_q["bis_priv_credit_gdp_pct"].shift(4)
    cn_q.index.name = "date"
    cn_q_path = os.path.join(PROC_DIR, "cn_quarterly_macro_clean.csv")
    cn_q.to_csv(cn_q_path)

    # Print clean common-sample coverage summaries
    us_core = us_q[["fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"]].dropna()
    us_cred = us_q[["fedfunds", "bis_priv_credit_gdp_d4", "cpi_yoy_pct"]].dropna()
    cn_core = cn_q[["bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct"]].dropna()
    cn_ann_core = ann_df[ann_df["country"] == "CHN"][["year", "NY.GNS.ICTR.ZS", "NE.GDI.FTOT.ZS", "FP.CPI.TOTL.ZG", "FR.INR.RINR"]].dropna()
    us_ann_core = ann_df[ann_df["country"] == "USA"][["year", "NY.GNS.ICTR.ZS", "NE.GDI.FTOT.ZS", "FP.CPI.TOTL.ZG", "FR.INR.RINR"]].dropna()

    print(f"  US Quarterly core (rate, real_inv_yoy, cpi_yoy):      {us_core.index.min().strftime('%Y-%m-%d')} .. {us_core.index.max().strftime('%Y-%m-%d')} (N={len(us_core)})")
    print(f"  US Quarterly BIS credit (rate, d4_cred, cpi_yoy):     {us_cred.index.min().strftime('%Y-%m-%d')} .. {us_cred.index.max().strftime('%Y-%m-%d')} (N={len(us_cred)})")
    print(f"  CN Quarterly BIS credit (pol_rate, d4_cred, cpi_yoy): {cn_core.index.min().strftime('%Y-%m-%d')} .. {cn_core.index.max().strftime('%Y-%m-%d')} (N={len(cn_core)})")
    print(f"  US Annual WDI complete 4-var: {int(us_ann_core['year'].min())}..{int(us_ann_core['year'].max())} (N={len(us_ann_core)})")
    print(f"  CN Annual WDI complete 4-var: {int(cn_ann_core['year'].min())}..{int(cn_ann_core['year'].max())} (N={len(cn_ann_core)})")

    # Save SHA256SUMS.txt for all raw files
    sha_lines = []
    for fname in sorted(os.listdir(RAW_DIR)):
        if fname == "SHA256SUMS.txt":
            continue
        fpath = os.path.join(RAW_DIR, fname)
        if os.path.isfile(fpath):
            sha_lines.append(f"{sha256_file(fpath)}  {fname}")
    with open(os.path.join(RAW_DIR, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sha_lines) + "\n")

    # Save machine-readable provenance JSON + Markdown report
    prov_json_path = os.path.join(ROOT, "data", "data_provenance_manifest.json")
    with open(prov_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cpi_us_missing_months": cpi_miss_dates,
            "common_samples": {
                "us_quarterly_core_n": int(len(us_core)),
                "us_quarterly_core_span": [us_core.index.min().strftime("%Y-%m-%d"), us_core.index.max().strftime("%Y-%m-%d")],
                "us_quarterly_bis_credit_n": int(len(us_cred)),
                "us_quarterly_bis_credit_span": [us_cred.index.min().strftime("%Y-%m-%d"), us_cred.index.max().strftime("%Y-%m-%d")],
                "cn_quarterly_bis_credit_n": int(len(cn_core)),
                "cn_quarterly_bis_credit_span": [cn_core.index.min().strftime("%Y-%m-%d"), cn_core.index.max().strftime("%Y-%m-%d")],
                "us_annual_wdi_n": int(len(us_ann_core)),
                "us_annual_wdi_span": [int(us_ann_core["year"].min()), int(us_ann_core["year"].max())],
                "cn_annual_wdi_n": int(len(cn_ann_core)),
                "cn_annual_wdi_span": [int(cn_ann_core["year"].min()), int(cn_ann_core["year"].max())],
            },
            "raw_files": manifest,
        }, f, indent=2)

    # Write human-readable data/DATA_PROVENANCE.md
    md_lines = [
        "# Phase 4 Official Macroeconomic Data Provenance & Cleaning Audit (`data/DATA_PROVENANCE.md`)",
        "",
        f"- **Generated (UTC)**: `{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Zero Hardcoding / Zero Look-Ahead Guarantee**: Every file below was downloaded directly from official World Bank WDI API v2, FRED, or BIS SDMX API v2 endpoints. Missing observations are preserved as `NaN` (zero arbitrary constant fill). Annual World Bank saving/investment ratios are NEVER linearly interpolated to quarterly frequency.",
        f"- **Monthly CPI completeness (`CPIAUCSL`)**: Missing monthly dates detected = `{cpi_miss_dates}`. Monthly 12-month YoY % change is computed on a complete calendar `MS` index BEFORE dropping NaNs so missing months never corrupt subsequent YoY values.",
        "",
        "## 1. Raw Official Downloaded Series Registry",
        "",
        "| Source | Series ID | Frequency | Unit | Observed Span | SHA-256 (first 12) | Raw File |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for m in manifest:
        if not m.get("ok"):
            continue
        span = m.get("date_range") or f"US: {m.get('usa_range', '-')}; CN: {m.get('chn_range', '-')}"
        md_lines.append(
            f"| {m['source']} | `{m['series_id']}` | {m['frequency']} | {m['unit']} | {span} | `{m['sha256'][:12]}` | `{m['file']}` |"
        )
    md_lines += [
        "",
        "## 2. Processed Clean Analysis Datasets (Strict Variable Separation)",
        "",
        f"1. `data/processed/us_china_annual_wdi_harmonized.csv`: Harmonized World Bank WDI annual US & China panel (US 4-var complete `{int(us_ann_core['year'].min())}–{int(us_ann_core['year'].max())}`, $N={len(us_ann_core)}$; CN 4-var complete `{int(cn_ann_core['year'].min())}–{int(cn_ann_core['year'].max())}`, $N={len(cn_ann_core)}$). Strictly separates Gross Savings `% of GDP`, Gross Fixed Capital Formation `% of GDP`, Real GFCF `% YoY`, and Private Credit `% of GDP`.",
        f"2. `data/processed/us_quarterly_macro_clean.csv`: Native quarterly US series (`{us_core.index.min().strftime('%Y-%m-%d')}–{us_core.index.max().strftime('%Y-%m-%d')}`, $N={len(us_core)}$ for `(fedfunds, real_inv_yoy_pct, cpi_yoy_pct)`; `{us_cred.index.min().strftime('%Y-%m-%d')}–{us_cred.index.max().strftime('%Y-%m-%d')}`, $N={len(us_cred)}$ for harmonized BIS credit triplet `(fedfunds, bis_priv_credit_gdp_d4, cpi_yoy_pct)`).",
        f"3. `data/processed/cn_quarterly_macro_clean.csv`: Native quarterly China series (`{cn_core.index.min().strftime('%Y-%m-%d')}–{cn_core.index.max().strftime('%Y-%m-%d')}`, $N={len(cn_core)}$ for harmonized BIS credit triplet `(bis_policy_rate_pct, bis_priv_credit_gdp_d4, cpi_yoy_oecd_pct)`). Strictly ZERO annual-to-quarterly interpolation.",
    ]
    with open(os.path.join(ROOT, "data", "DATA_PROVENANCE.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\nCOMPLETED Phase 4.1 official data download & cleaning cleanly!")


if __name__ == "__main__":
    main()
