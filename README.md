## MA634 Financial Risk Management — Assignment

This repository contains the code and outputs to construct and backtest Global Minimum Variance (GMV), Tangency (mean–variance efficient), Equal-Weight (EW), and Active-Alpha portfolios against the NIFTY 50, using a rolling 6M formation / 3M holding window from 2009–2022. It also estimates and backtests 99% historical VaR at a 3-month horizon.

### Files
- `Assignment_EntryNumber_Codes.py`: main Python script (rename to your actual entry number before submission).
- `Stocks_data.csv`: daily closing prices for Nifty 50 constituents (last column is `NIFTY Index`).
- `market_Factor_risk_Free.csv`: factors with columns `Date`, `MF` (market excess return, percentage), `RF` (daily risk-free, decimal).
- Outputs generated on run:
  - `rolling_3m_returns.csv` (n × 5): columns `GMV, MV, EW, Active, NIFTY50`.
  - `cumulative_returns.png`: cumulative growth of $1 across windows.
  - `performance_table.csv`: mean (annualized), window std, Sharpe (annualized), and IR vs NIFTY.
  - `var_vs_realized.png`: time-series of 3M 99% historical VaR (negative) and realized returns with violation counts.
- `requirements.txt` for reproducible environment.

### How to run
1. Ensure the two CSVs are in the same folder as the script (this `FRM` folder).
2. Create a Python environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python Assignment_EntryNumber_Codes.py
   ```
4. On success, the four output files listed above will be saved in this folder.

### Methodology (concise)
- Returns: daily simple returns (decimals) from prices; raw series in decimals everywhere.
- Common dates: we intersect trading days across stocks and the factor file and keep only the overlap.
- Formation statistics: for a given 6M formation window with N eligible stocks (no missing within the window),
  - Mean vector `μ̂` is the sample daily mean, and `Σ̂` is the sample covariance (daily).
  - GMV: `w ∝ Σ̂⁻¹ 1`, normalized to sum to 1.
  - Tangency (MV): `w ∝ Σ̂⁻¹ (μ̂ − r_f 1)`, normalized to sum to 1, where `r_f` is the average daily RF over the formation window.
  - EW: equal weight over eligible stocks.
  - Active: For each stock, run CAPM on formation-window excess returns:
    `(R_i − RF) = α_i + β_i MF + ε_i` (MF converted to decimal). Select stocks with a statistically significant non-zero α at 95% and weight them equally. If none qualify, the Active portfolio becomes the market (NIFTY 50) for that window.
- Holding returns: Use fixed weights from formation and compound daily returns over the 3M holding window (no rebalancing). The NIFTY 50 3M return is computed from its daily returns.
- Rolling windows: Start with Jan–Jun 2009 (formation) / Jul–Sep 2009 (holding). Shift both by 3 months until the last holding Oct–Dec 2022.

### VaR methodology (99%, 3M)
- For each window, let `L` be the number of trading days in the 3M holding period.
- Using formation-window data, compute rolling `L`-day compounded returns for the fixed portfolio weights (or the market series for Active fallback).
- Historical VaR at 99% is the 1st percentile of the `L`-day return distribution. We store VaR as a negative number. A violation occurs when the realized 3M return is below the VaR line.

### Performance reporting
- Cumulative returns: compound 3M holding returns sequentially.
- Annualization choices:
  - 3 months ≈ 63 trading days; 1 year ≈ 252 trading days ⇒ ~4 windows per year.
  - Annualized mean: convert 3M simple returns to log-returns, average over windows, multiply by 4, then exponentiate back to a simple annual return.
  - Sharpe ratio: computed on 3M windows; annualize as `SR_ann = SR_win × sqrt(4)`.
  - Information ratio vs NIFTY 50: use window spreads and the same annualization. (We document RF=0 in Sharpe for simplicity; you may swap to a per-window compounded RF by enhancing the code to compound `RF` over each holding window.)

### Assumptions & choices
- Fully invested (sum of weights = 1); no other constraints (shorts allowed implicitly via covariance inverse). You may add long-only bounds if required (needs a QP solver).
- Numerical stability: use pseudo-inverse and a tiny ridge term when inverting `Σ̂`.
- Eligible stocks: within each formation window, drop stocks with any missing daily returns.
- Active portfolio: equal-weight among significant α names; market fallback if none.

### Reproducing the deliverables
After running the script:
- Include `rolling_3m_returns.csv` in your report appendix or submit alongside.
- Paste `cumulative_returns.png`, `var_vs_realized.png`, and the contents of `performance_table.csv` into your PDF write-up.

### Rename for submission
Per instructions, rename the code file to: `Assignment <YourEntryNumber> Codes.py` and the PDF report to: `Assignment <YourEntryNumber> Solutions.pdf`.




