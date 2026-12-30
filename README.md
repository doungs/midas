Replication Package: Shrinking the Round Lot

This repository reproduces all empirical tables and Figure 1 for
"Shrinking the Round Lot: Odd-Lot Transparency, Hidden Liquidity, and Order
Cancellation Across US Exchanges". All author and system identifiers have been
removed for double-anonymized peer review.

Requirements
------------
Install dependencies in Python 3.10+:

    pip install -r requirements.txt

Contents of requirements.txt:
    numpy
    pandas
    pyarrow
    yfinance
    pyfixest
    matplotlib

Raw Data Sources
----------------
1. SEC MIDAS Security-by-Exchange Archives (2025 Q3-2026 Q3):
   Download the five quarterly ZIP archives (2025q3, 2025q4, 2026q1, 2026q2,
   2026q3) from the SEC Metrics by Individual Security and Exchange page and
   unzip each quarter into its own subfolder under data/:

       data/
         2025q3/
         2025q4/
         2026q1/
         2026q2/
         2026q3/

2. Daily Evaluation-Month Closing Prices:
   The notebook fetches unadjusted daily closing prices for September 2025 and
   March 2026 via yfinance, filters out non-standard symbols (length > 5 or
   containing $, ^, /, or spaces), and caches the result to
   output/daily_closes.csv with incremental batch checkpointing.

Configuration and Execution
---------------------------
Set MIDAS_DATA_DIR if your extracted quarter folders live outside ./data:

    export MIDAS_DATA_DIR="/path/to/midas"

Open jupyter_replication.md in JupyterLab / VS Code (or convert with Jupytext)
and execute cells 1 through 6 sequentially.

Outputs Produced
----------------
- output/daily_closes.csv               Cached Sep 2025 and Mar 2026 daily closes.
- output/midas_round_lot_panel.parquet  Stacked security-by-exchange-by-day cohort panel.
- output/table1_baseline.tex            Baseline stacked TWFE estimates within +/-$25.00 of $250.00.
- output/figure1_event_study.pdf        Weekly event-study estimates for hidden_rate around Nov 3, 2025.
- Console LaTeX rows for bandwidth/donut/placebo checks (Table 2), cohort split (Table 3),
  and exchange fee-model split (Table 4).
