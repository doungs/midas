# Shrinking the Round Lot — Anonymized Replication Notebook

Double-anonymized replication pipeline reproducing Tables 1–4 and Figure 1 using public SEC MIDAS archives (2025 Q3–2026 Q3) and evaluation-month daily closing prices. No personal paths, usernames, or cached cell outputs are included.

## Cell 1: Configuration and Helper Functions

```python
import os
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import pyfixest as pf
import matplotlib.pyplot as plt

DATA_DIR = Path(os.environ.get("MIDAS_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("MIDAS_OUT_DIR", "output"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLOSES_CSV = OUT_DIR / "daily_closes.csv"
PANEL_PARQUET = OUT_DIR / "midas_round_lot_panel.parquet"
TABLE1_TEX = OUT_DIR / "table1_baseline.tex"
FIG1_PDF = OUT_DIR / "figure1_event_study.pdf"
BATCH_SIZE = 20

FEE_MAP = {
    "Bats-Y": "Inverted",
    "Boston": "Inverted",
    "Edge-A": "Inverted",
    "Arca": "Maker-Taker",
    "Bats-Z": "Maker-Taker",
    "Edge-X": "Maker-Taker",
    "MEMX": "Maker-Taker",
    "MIAX": "Maker-Taker",
    "Nasdaq": "Maker-Taker",
    "Phlx": "Maker-Taker",
    "IEX": "Other",
    "Amex": "Other",
    "CHX": "Other",
}

def find_csvs(base_dir: Path) -> list[Path]:
    subfolders = sorted(
        d for d in base_dir.iterdir() if d.is_dir() and d.name != OUT_DIR.name
    )
    csvs: list[Path] = []
    for folder in subfolders:
        found = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
        )
        csvs.extend(found)
    if not csvs:
        raise FileNotFoundError(f"No CSV files found under subfolders of {base_dir}")
    return csvs

def is_clean_equity(sym: str) -> bool:
    if not sym or sym == "NAN" or len(sym) > 5:
        return False
    return not any(ch in sym for ch in ["$", "^", "/", " "])

def find_col(df: pd.DataFrame, prefix: str) -> pd.Series:
    target = prefix.lower()
    for col in df.columns:
        if col.replace(" ", "").lower().startswith(target):
            return df[col]
    raise KeyError(f"Missing column with prefix {prefix!r}")

def safe_ratio(num: pd.Series, den: pd.Series) -> np.ndarray:
    return np.where(den > 0, num / den, np.nan)
```

## Cell 2: Fetch and Cache Evaluation-Month Daily Closes (September 2025 and March 2026)

```python
csvs = find_csvs(DATA_DIR)

tickers: set[str] = set()
for p in csvs:
    col = pd.read_csv(p, usecols=["Ticker"])["Ticker"]
    tickers.update(col.dropna().astype(str).str.strip().str.upper())

clean_tickers = sorted(t for t in tickers if is_clean_equity(t))

done_tickers: set[str] = set()
if CLOSES_CSV.exists():
    done_tickers = set(
        pd.read_csv(CLOSES_CSV, usecols=["Ticker"])["Ticker"].astype(str).str.upper()
    )

todo = [t for t in clean_tickers if t not in done_tickers]
for i in range(0, len(todo), BATCH_SIZE):
    batch = [t.replace(".", "-") for t in todo[i : i + BATCH_SIZE]]
    raw = pd.DataFrame()
    for attempt in range(3):
        try:
            raw = yf.download(
                batch,
                start="2025-09-01",
                end="2026-04-01",
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=False,
            )
            break
        except Exception:
            time.sleep(15 * (attempt + 1))

    rows = []
    if not raw.empty:
        if isinstance(raw.columns, pd.MultiIndex):
            for sym in raw.columns.get_level_values(0).unique():
                if "Close" not in raw[sym]:
                    continue
                s = raw[sym]["Close"].dropna()
                s = s.loc[
                    ((s.index >= "2025-09-01") & (s.index <= "2025-09-30"))
                    | ((s.index >= "2026-03-01") & (s.index <= "2026-03-31"))
                ]
                if not s.empty:
                    rows.append(
                        pd.DataFrame(
                            {
                                "Ticker": sym.replace("-", "."),
                                "Date": s.index.strftime("%Y-%m-%d"),
                                "Close": s.values,
                            }
                        )
                    )
        elif "Close" in raw.columns:
            s = raw["Close"].dropna()
            s = s.loc[
                ((s.index >= "2025-09-01") & (s.index <= "2025-09-30"))
                | ((s.index >= "2026-03-01") & (s.index <= "2026-03-31"))
            ]
            if not s.empty:
                rows.append(
                    pd.DataFrame(
                        {
                            "Ticker": batch[0].replace("-", "."),
                            "Date": s.index.strftime("%Y-%m-%d"),
                            "Close": s.values,
                        }
                    )
                )

    if rows:
        pd.concat(rows, ignore_index=True).to_csv(
            CLOSES_CSV, mode="a", header=not CLOSES_CSV.exists(), index=False
        )
    time.sleep(2.0)

closes = pd.read_csv(CLOSES_CSV).drop_duplicates()
closes.to_csv(CLOSES_CSV, index=False)
```

## Cell 3: Build Stacked Cohort Panel

```python
px = closes.copy()
px["Ticker"] = px["Ticker"].astype(str).str.strip().str.upper()
px["Date"] = pd.to_datetime(px["Date"])

windows = [
    ("2025-09-01", "2025-09-30", "2025-07-01", "2026-04-30", "2025-11-03", "2025_Nov"),
    ("2026-03-01", "2026-03-31", "2026-01-01", "2026-09-30", "2026-05-01", "2026_May"),
]
eval_parts = []
for ev_s, ev_e, win_s, win_e, eff_s, cohort in windows:
    avg = (
        px.loc[(px["Date"] >= ev_s) & (px["Date"] <= ev_e)]
        .groupby("Ticker", as_index=False)["Close"]
        .mean()
        .rename(columns={"Close": "eval_avg_close"})
    )
    avg["cohort"] = cohort
    avg["win_start"] = pd.Timestamp(win_s)
    avg["win_end"] = pd.Timestamp(win_e)
    avg["eff_start"] = pd.Timestamp(eff_s)
    avg["dist_250"] = avg["eval_avg_close"] - 250.00
    avg["treated_250"] = (avg["eval_avg_close"] > 250.00).astype("int8")
    eval_parts.append(avg)

eval_tbl = pd.concat(eval_parts, ignore_index=True)

frames = []
for p in csvs:
    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    if "Exchange" not in df.columns:
        df["Exchange"] = p.stem.split("_")[-1]
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="mixed")

    trade_vol = find_col(df, "TradeVol(")
    order_vol = find_col(df, "OrderVol(")
    odd_lot_vol = find_col(df, "OddLotVol(")
    hidden_vol = find_col(df, "HiddenVol(")
    trade_vol_hid = find_col(df, "TradeVolForHidden(")

    df["cancel_to_trade"] = safe_ratio(df["Cancels"], df["LitTrades"])
    df["trade_to_order_vol"] = safe_ratio(trade_vol, order_vol)
    df["odd_lot_rate"] = safe_ratio(df["OddLots"], df["Trades"])
    df["odd_lot_vol_share"] = safe_ratio(odd_lot_vol, trade_vol)
    df["hidden_rate"] = safe_ratio(df["Hidden"], df["TradesForHidden"])
    df["hidden_vol_share"] = safe_ratio(hidden_vol, trade_vol_hid)

    merged = df.merge(eval_tbl, on="Ticker", how="inner")
    merged = merged.loc[
        (merged["Date"] >= merged["win_start"]) & (merged["Date"] <= merged["win_end"])
    ].copy()
    merged["post"] = (merged["Date"] >= merged["eff_start"]).astype("int8")
    frames.append(merged)

panel = pd.concat(frames, ignore_index=True)
panel.to_parquet(PANEL_PARQUET, index=False)
```

## Cell 4: Table 1 — Baseline Stacked Two-Way Fixed Effects Around $250.00

```python
sub = pd.read_parquet(
    PANEL_PARQUET,
    filters=[("dist_250", ">=", -25.0), ("dist_250", "<=", 25.0)],
).copy()

for col in ["cancel_to_trade", "trade_to_order_vol"]:
    lo = sub.groupby(["Exchange", "Date"])[col].transform(lambda s: s.quantile(0.01))
    hi = sub.groupby(["Exchange", "Date"])[col].transform(lambda s: s.quantile(0.99))
    sub[col] = sub[col].clip(lo, hi)

sub["treat_post"] = sub["treated_250"] * sub["post"]
sub["fe_sec_ex_coh"] = (
    sub["Ticker"].astype(str)
    + "_"
    + sub["Exchange"].astype(str)
    + "_"
    + sub["cohort"].astype(str)
)
sub["fe_ex_dt_coh"] = (
    sub["Exchange"].astype(str)
    + "_"
    + sub["Date"].astype(str)
    + "_"
    + sub["cohort"].astype(str)
)

outcomes = [
    "odd_lot_rate",
    "odd_lot_vol_share",
    "hidden_rate",
    "hidden_vol_share",
    "cancel_to_trade",
    "trade_to_order_vol",
]
t1_models = [
    pf.feols(
        f"{y} ~ treat_post | fe_sec_ex_coh + fe_ex_dt_coh",
        data=sub,
        vcov={"CRV1": "Ticker + Date"},
    )
    for y in outcomes
]
TABLE1_TEX.write_text(pf.etable(t1_models, type="tex"), encoding="utf-8")
print(pf.etable(t1_models))
```

## Cell 5: Tables 2, 3, and 4 — Bandwidth, Donut, Placebos, Cohort Split, and Fee-Model Split

```python
def fmt_model(m, term: str) -> tuple[str, str, str, str]:
    b, se, p = m.coef()[term], m.se()[term], m.pvalue()[term]
    stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    return f"{b:.3f}{stars}", f"({se:.3f})", f"{m._N:,}", f"{m._r2:.3f}"

wide = pd.read_parquet(
    PANEL_PARQUET,
    filters=[("dist_250", ">=", -115.0), ("dist_250", "<=", 50.0)],
).copy()
wide["fe_sec_ex_coh"] = (
    wide["Ticker"].astype(str)
    + "_"
    + wide["Exchange"].astype(str)
    + "_"
    + wide["cohort"].astype(str)
)
wide["fe_ex_dt_coh"] = (
    wide["Exchange"].astype(str)
    + "_"
    + wide["Date"].astype(str)
    + "_"
    + wide["cohort"].astype(str)
)

def fit_cutoff(data: pd.DataFrame, cutoff: float) -> tuple[str, str, str, str]:
    d = data.copy()
    d["tp"] = (d["eval_avg_close"] > cutoff).astype("int8") * d["post"]
    m = pf.feols(
        "hidden_rate ~ tp | fe_sec_ex_coh + fe_ex_dt_coh",
        data=d,
        vcov={"CRV1": "Ticker + Date"},
    )
    return fmt_model(m, "tp")

t2_cols = [
    fit_cutoff(wide.loc[wide["dist_250"].between(-12.5, 12.5)], 250.0),
    fit_cutoff(wide.loc[wide["dist_250"].between(-25.0, 25.0)], 250.0),
    fit_cutoff(wide.loc[wide["dist_250"].between(-50.0, 50.0)], 250.0),
    fit_cutoff(
        wide.loc[wide["dist_250"].between(-25.0, 25.0) & (wide["dist_250"].abs() > 2.0)],
        250.0,
    ),
    fit_cutoff(wide.loc[wide["eval_avg_close"].between(135.0, 165.0)], 150.0),
    fit_cutoff(wide.loc[wide["eval_avg_close"].between(185.0, 215.0)], 200.0),
]

print("Table 2 (Bandwidth, Donut & Placebos):")
for row_idx in range(4):
    print(" & ".join(c[row_idx] for c in t2_cols))

print("\nTable 3 (Cohort Split):")
for coh in ["2025_Nov", "2026_May"]:
    csub = sub.loc[sub["cohort"] == coh]
    for y in ["odd_lot_rate", "hidden_rate", "cancel_to_trade"]:
        m = pf.feols(
            f"{y} ~ treat_post | fe_sec_ex_coh + fe_ex_dt_coh",
            data=csub,
            vcov={"CRV1": "Ticker + Date"},
        )
        print(coh, y, fmt_model(m, "treat_post"))

print("\nTable 4 (Cohort 1 Fee-Model Split):")
c1_fee = sub.loc[sub["cohort"] == "2025_Nov"].copy()
c1_fee["fee_model"] = c1_fee["Exchange"].astype(str).map(FEE_MAP).fillna("Other")
for grp in ["Maker-Taker", "Inverted", "Other"]:
    m = pf.feols(
        "hidden_rate ~ treat_post | fe_sec_ex_coh + fe_ex_dt_coh",
        data=c1_fee.loc[c1_fee["fee_model"] == grp],
        vcov={"CRV1": "Ticker + Date"},
    )
    print(grp, fmt_model(m, "treat_post"))
```

## Cell 6: Figure 1 — Cohort 1 Weekly Event Study Around November 3, 2025

```python
c1 = sub.loc[sub["cohort"] == "2025_Nov"].copy()
c1["Date"] = pd.to_datetime(c1["Date"])
c1["rel_week"] = np.floor((c1["Date"] - pd.Timestamp("2025-11-03")).dt.days / 7).astype(int)
c1 = c1.loc[c1["rel_week"].between(-12, 16)].copy()
c1["fe_sec_ex"] = c1["Ticker"].astype(str) + "_" + c1["Exchange"].astype(str)
c1["fe_ex_dt"] = c1["Exchange"].astype(str) + "_" + c1["Date"].astype(str)

es_mod = pf.feols(
    "hidden_rate ~ i(rel_week, treated_250, ref=-1) | fe_sec_ex + fe_ex_dt",
    data=c1,
    vcov={"CRV1": "Ticker + Date"},
)

coefs, ses = es_mod.coef(), es_mod.se()
es_rows = [{"rel_week": -1, "beta": 0.0, "se": 0.0}]
for idx, val in coefs.items():
    clean = str(idx).replace("treated_250", "")
    nums = [int(n) for n in re.findall(r"-?\d+", clean) if -12 <= int(n) <= 16]
    if nums:
        es_rows.append({"rel_week": nums[-1], "beta": float(val), "se": float(ses[idx])})

es = (
    pd.DataFrame(es_rows)
    .drop_duplicates(subset=["rel_week"])
    .sort_values("rel_week")
    .reset_index(drop=True)
)

fig, ax = plt.subplots(figsize=(8.2, 4.4))
ax.axhline(0, color="#444444", linewidth=0.9, linestyle="--")
ax.axvline(-0.5, color="#8B0000", linewidth=1.1, linestyle=":", label="Nov 3, 2025 Rollout")
ax.errorbar(
    es["rel_week"],
    es["beta"],
    yerr=1.96 * es["se"],
    fmt="o-",
    color="#1f4e79",
    ecolor="#1f4e79",
    elinewidth=1.0,
    capsize=2.5,
    markersize=4.5,
    linewidth=1.2,
)
ax.set_xlabel("Weeks Relative to November 3, 2025 Round-Lot Rollout")
ax.set_ylabel("Treated × Week Effect on Hidden Rate")
ax.set_xticks(range(-12, 17, 2))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(FIG1_PDF, format="pdf", bbox_inches="tight")
plt.close(fig)
```
