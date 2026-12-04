# Phase 4 Official Macroeconomic Data Provenance & Cleaning Audit (`data/DATA_PROVENANCE.md`)

- **Generated (UTC)**: `2026-11-29T11:26:01Z`
- **Zero Hardcoding / Zero Look-Ahead Guarantee**: Every file below was downloaded directly from official World Bank WDI API v2, FRED, or BIS SDMX API v2 endpoints. Missing observations are preserved as `NaN` (zero arbitrary constant fill). Annual World Bank saving/investment ratios are NEVER linearly interpolated to quarterly frequency.
- **Monthly CPI completeness (`CPIAUCSL`)**: Missing monthly dates detected = `['2025-10']`. Monthly 12-month YoY % change is computed on a complete calendar `MS` index BEFORE dropping NaNs so missing months never corrupt subsequent YoY values.

## 1. Raw Official Downloaded Series Registry

| Source | Series ID | Frequency | Unit | Observed Span | SHA-256 (first 12) | Raw File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| World Bank WDI API v2 | `NY.GNS.ICTR.ZS` | Annual | % of GDP | US: 1970-2024 (n=55); CN: 1982-2024 (n=43) | `d9ae5c46e68e` | `data/raw/WB_NY.GNS.ICTR.ZS.json` |
| World Bank WDI API v2 | `NE.GDI.FTOT.ZS` | Annual | % of GDP | US: 1970-2024 (n=55); CN: 1960-2024 (n=65) | `e0e9c9a221cc` | `data/raw/WB_NE.GDI.FTOT.ZS.json` |
| World Bank WDI API v2 | `NE.GDI.TOTL.ZS` | Annual | % of GDP | US: 1970-2024 (n=55); CN: 1960-2024 (n=65) | `a2ae15c96dca` | `data/raw/WB_NE.GDI.TOTL.ZS.json` |
| World Bank WDI API v2 | `NE.GDI.FTOT.KD.ZG` | Annual | % YoY | US: 1971-2024 (n=54); CN: NONE | `79fd18414326` | `data/raw/WB_NE.GDI.FTOT.KD.ZG.json` |
| World Bank WDI API v2 | `FP.CPI.TOTL.ZG` | Annual | % YoY | US: 1960-2024 (n=65); CN: 1987-2025 (n=39) | `95c1280d67a1` | `data/raw/WB_FP.CPI.TOTL.ZG.json` |
| World Bank WDI API v2 | `FR.INR.RINR` | Annual | % p.a. | US: 1961-2021 (n=61); CN: 1980-2024 (n=45) | `976a59716056` | `data/raw/WB_FR.INR.RINR.json` |
| World Bank WDI API v2 | `FR.INR.LEND` | Annual | % p.a. | US: 1960-2021 (n=62); CN: 1980-2024 (n=45) | `f4ab360e7d31` | `data/raw/WB_FR.INR.LEND.json` |
| World Bank WDI API v2 | `FS.AST.PRVT.GD.ZS` | Annual | % of GDP | US: 1960-2025 (n=66); CN: 1977-2024 (n=48) | `3b0cbf73018a` | `data/raw/WB_FS.AST.PRVT.GD.ZS.json` |
| World Bank WDI API v2 | `NY.GDP.MKTP.KD.ZG` | Annual | % YoY | US: 1961-2025 (n=65); CN: 1961-2025 (n=65) | `006c34429d0c` | `data/raw/WB_NY.GDP.MKTP.KD.ZG.json` |
| FRED (Federal Reserve Bank of St. Louis) | `FEDFUNDS` | Monthly | % p.a. | 1954-07-01 to 2026-10-01 | `06ded1625e05` | `data/raw/FRED_FEDFUNDS.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `GS10` | Monthly | % p.a. | 1953-04-01 to 2026-10-01 | `018e609eb98c` | `data/raw/FRED_GS10.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `CPIAUCSL` | Monthly | Index | 1947-01-01 to 2026-10-01 | `c9be2d4909ff` | `data/raw/FRED_CPIAUCSL.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `PCEPILFE` | Monthly | Index | 1959-01-01 to 2026-10-01 | `9700c9781bf6` | `data/raw/FRED_PCEPILFE.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `GPDIC1` | Quarterly | Bil. 2017$ | 1947-01-01 to 2026-07-01 | `642c285d620c` | `data/raw/FRED_GPDIC1.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `GDPC1` | Quarterly | Bil. 2017$ | 1947-01-01 to 2026-07-01 | `594247814923` | `data/raw/FRED_GDPC1.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `PSAVERT` | Monthly | % of DPI | 1959-01-01 to 2026-10-01 | `88ca80cff17b` | `data/raw/FRED_PSAVERT.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `QUSPAM770A` | Quarterly | % of GDP | 1947-10-01 to 2026-01-01 | `1c967fe479de` | `data/raw/FRED_QUSPAM770A.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `INTDSRCNM193N` | Monthly | % p.a. | 1990-03-01 to 2025-06-01 | `3981e8035b5e` | `data/raw/FRED_INTDSRCNM193N.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `IRSTCI01CNM156N` | Monthly | % p.a. | 1990-03-01 to 2025-06-01 | `c8abc7d4ca28` | `data/raw/FRED_IRSTCI01CNM156N.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `CPALTT01CNM659N` | Monthly | % YoY | 1987-01-01 to 2025-04-01 | `c73c9d37fdd7` | `data/raw/FRED_CPALTT01CNM659N.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `CHNCPIALLMINMEI` | Monthly | Index | 1993-01-01 to 2025-04-01 | `d619f4f86bf5` | `data/raw/FRED_CHNCPIALLMINMEI.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `QCNPAM770A` | Quarterly | % of GDP | 1985-10-01 to 2026-01-01 | `c68349581513` | `data/raw/FRED_QCNPAM770A.csv` |
| FRED (Federal Reserve Bank of St. Louis) | `CHNGDPNQDSMEI` | Quarterly | CNY | 1992-01-01 to 2023-07-01 | `2d30945bea56` | `data/raw/FRED_CHNGDPNQDSMEI.csv` |
| BIS SDMX REST API v2 (WS_CBPOL) | `WS_CBPOL/M.US+CN` | Monthly | % p.a. | US: 1954-07 to 2026-10 (n=868); CN: 1996-01 to 2026-10 (n=370) | `245f72233221` | `data/raw/BIS_WS_CBPOL_US_CN.csv` |

## 2. Processed Clean Analysis Datasets (Strict Variable Separation)

1. `data/processed/us_china_annual_wdi_harmonized.csv`: Harmonized World Bank WDI annual US & China panel (US 4-var complete `1970–2021`, $N=52$; CN 4-var complete `1987–2024`, $N=38$). Strictly separates Gross Savings `% of GDP`, Gross Fixed Capital Formation `% of GDP`, Real GFCF `% YoY`, and Private Credit `% of GDP`.
2. `data/processed/us_quarterly_macro_clean.csv`: Native quarterly US series (`1954-07-01–2026-07-01`, $N=289$ for `(fedfunds, real_inv_yoy_pct, cpi_yoy_pct)`; `1954-07-01–2026-01-01`, $N=287$ for harmonized BIS credit triplet `(fedfunds, bis_priv_credit_gdp_d4, cpi_yoy_pct)`).
3. `data/processed/cn_quarterly_macro_clean.csv`: Native quarterly China series (`1996-01-01–2025-04-01`, $N=118$ for harmonized BIS credit triplet `(bis_policy_rate_pct, bis_priv_credit_gdp_d4, cpi_yoy_oecd_pct)`). Strictly ZERO annual-to-quarterly interpolation.
