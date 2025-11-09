#!/usr/bin/env python3
"""
MA634: Financial Risk Management — Assignment Engine

This script builds and backtests four portfolios — GMV, Tangency (mean–variance efficient),
Equal-Weight (EW), and an Active-Alpha portfolio — against NIFTY 50 using a rolling
6-month formation / 3-month holding scheme from 2009–2022. It also estimates and
backtests 99% historical VaR at the 3-month horizon.

Outputs (written into the same folder as this script):
  - rolling_3m_returns.csv      : n x 5 matrix of holding-period returns [GMV, MV, EW, Active, NIFTY50]
  - cumulative_returns.png      : cumulative return plot for the 5 series
  - performance_table.csv       : summary performance metrics
  - var_vs_realized.png         : VaR (99%, 3M) vs realized holding returns and violation counts

Notes and conventions:
  - Uses daily simple returns (decimals) for all internal calculations.
  - Annualization: 3 months ≈ 63 trading days, 1 year ≈ 252 trading days. There are ~4 windows per year.
  - Sharpe/IR annualization: multiply the window Sharpe/IR by sqrt(4). Annualized mean is derived via
    log-compounding the 3M returns (details in README).
  - Tangency portfolio is computed with full-investment normalization (no leverage to RF). GMV and MV
    are unconstrained except for sum of weights = 1. For numerical stability, we use a Moore–Penrose
    pseudo-inverse or a tiny ridge when inverting covariances.
  - Active portfolio: select stocks with statistically significant non-zero alpha at 95% (CAPM on
    formation window excess returns). Weight selected names equally. If none qualify, use market (NIFTY 50).
"""

import os
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import linalg
import statsmodels.api as sm


# -------------------------------
# User-editable file names
# -------------------------------
STOCKS_FILE = "Stocks_data.csv"                # provided daily prices
FACTORS_FILE = "market_Factor_risk_Free.csv"   # MF (percent), RF (decimal)


# -------------------------------
# Helper utilities
# -------------------------------
def _to_datetime_series(series: pd.Series) -> pd.Series:
    """Parse a date-like series into pandas datetime, robust to DD-MM-YYYY or YYYY-MM-DD.

    We try dayfirst=True first as the sample shows '01-01-2009'.
    """
    dt = pd.to_datetime(series, errors="coerce", dayfirst=True)
    # If many NaT, retry with default parser (year-first)
    if dt.isna().mean() > 0.3:
        dt = pd.to_datetime(series, errors="coerce", dayfirst=False)
    return dt


def compound_simple(returns: np.ndarray) -> float:
    """Compound a vector of simple returns into a single-period simple return."""
    return float(np.prod(1.0 + returns) - 1.0)


def safe_pinv(mat: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """Pseudo-inverse with a tiny ridge for stability on near-singular covariances."""
    m = mat.copy()
    # Add ridge on the diagonal if matrix is square; for non-square, pinv is fine as-is
    if m.ndim == 2 and m.shape[0] == m.shape[1]:
        m = m + ridge * np.eye(m.shape[0])
    return linalg.pinv(m)


def gmv_weights(cov: np.ndarray) -> np.ndarray:
    """Global Minimum Variance weights under sum(weights)=1 (no other constraints)."""
    inv_cov = safe_pinv(cov)
    ones = np.ones((cov.shape[0], 1))
    numer = inv_cov @ ones
    denom = float(ones.T @ inv_cov @ ones)
    w = (numer / denom).ravel()
    return w


def tangency_weights(mu: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    """Tangency (mean-variance efficient) weights normalized to sum to 1.

    w ∝ Σ^{-1} (μ - rf·1); then scaled to sum(weights)=1.
    """
    inv_cov = safe_pinv(cov)
    ones = np.ones_like(mu)
    k = inv_cov @ (mu - rf * ones)
    s = float(np.sum(k))
    if abs(s) < 1e-12:
        # Degenerate case: fall back to GMV
        return gmv_weights(cov)
    return (k / s).ravel()


def equal_weight(n: int) -> np.ndarray:
    """Equal-weight vector for n assets."""
    return np.ones(n) / float(n)


@dataclass
class WindowSpec:
    formation_start: pd.Timestamp
    formation_end: pd.Timestamp
    holding_start: pd.Timestamp
    holding_end: pd.Timestamp


def build_windows(start_year: int = 2009, end_year: int = 2022) -> List[WindowSpec]:
    """Create rolling 6M formation / 3M holding windows (shift by 3M) across calendar months.

    First: formation Jan–Jun 2009; holding Jul–Sep 2009. Then shift by 3 months.
    Last holding should end by Dec 2022.
    """
    windows: List[WindowSpec] = []

    # Month index stepping in +3M increments from Jan 2009
    current = pd.Timestamp(year=start_year, month=1, day=1)
    last_holding_end = pd.Timestamp(year=end_year, month=12, day=31)

    while True:
        form_start = current.normalize().replace(day=1)
        form_end = (form_start + pd.DateOffset(months=6) - pd.DateOffset(days=1)).normalize()
        hold_start = (form_end + pd.DateOffset(days=1)).normalize()
        hold_end = (hold_start + pd.DateOffset(months=3) - pd.DateOffset(days=1)).normalize()

        if hold_end > last_holding_end:
            break

        windows.append(WindowSpec(
            formation_start=form_start,
            formation_end=form_end,
            holding_start=hold_start,
            holding_end=hold_end,
        ))

        # Move 3 months forward
        current = current + pd.DateOffset(months=3)

    return windows


def load_data(stocks_path: str, factors_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and preprocess price and factor data.

    - Prices: parse dates, coerce non-numeric, and keep raw prices. No forward filling here.
    - Factors: parse dates; MF in percent (convert to decimal); RF already decimal.
    """
    prices_raw = pd.read_csv(stocks_path)
    # Standardize date column name
    date_col = [c for c in prices_raw.columns if c.lower().startswith("date") or c.lower().startswith("dates")]
    if not date_col:
        raise ValueError("Could not find 'Date' column in stocks file.")
    date_col = date_col[0]
    prices_raw[date_col] = _to_datetime_series(prices_raw[date_col])
    prices_raw = prices_raw.dropna(subset=[date_col])
    prices_raw = prices_raw.set_index(date_col).sort_index()

    # Coerce all non-date columns to numeric (turn '#N/A N/A' etc into NaN)
    for c in prices_raw.columns:
        prices_raw[c] = pd.to_numeric(prices_raw[c], errors="coerce")

    # Identify the index column (expected to contain 'NIFTY')
    idx_cols = [c for c in prices_raw.columns if "NIFTY" in c.upper()]
    if not idx_cols:
        raise ValueError("Could not find NIFTY index column in stocks file.")
    nifty_col = idx_cols[-1]  # last column usually

    # Factors
    factors = pd.read_csv(factors_path)
    if "Date" not in factors.columns:
        # attempt a case-insensitive fallback
        f_date_col = [c for c in factors.columns if c.lower() == "date"]
        if not f_date_col:
            raise ValueError("Could not find 'Date' in factors file.")
        factors = factors.rename(columns={f_date_col[0]: "Date"})
    factors["Date"] = _to_datetime_series(factors["Date"]).dt.normalize()
    factors = factors.dropna(subset=["Date"]).set_index("Date").sort_index()

    # MF is in percent; convert to decimal. RF is decimal already
    if "MF" not in factors.columns or "RF" not in factors.columns:
        raise ValueError("Factors file must contain columns 'MF' and 'RF'.")
    factors["MF"] = pd.to_numeric(factors["MF"], errors="coerce") / 100.0
    factors["RF"] = pd.to_numeric(factors["RF"], errors="coerce")

    return prices_raw, factors


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple returns from price levels."""
    rets = prices.pct_change().dropna(how="all")
    return rets


def align_common_dates(stock_rets: pd.DataFrame, factors: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Intersect trading dates across stocks and factors (assignment Step 1)."""
    common = stock_rets.index.intersection(factors.index)
    stock_rets = stock_rets.loc[common].sort_index()
    factors = factors.loc[common].sort_index()
    return stock_rets, factors


def slice_calendar(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Return rows whose index is within [start, end] by calendar dates."""
    return df.loc[(df.index >= start) & (df.index <= end)]


def capm_alpha_pvalue(y_excess: pd.Series, mf: pd.Series) -> Tuple[float, float, float]:
    """Run CAPM regression (y_excess = alpha + beta*MF + eps) and return (alpha, t_alpha, p_alpha)."""
    X = sm.add_constant(mf.values)
    model = sm.OLS(y_excess.values, X, missing="drop")
    res = model.fit()
    alpha = float(res.params[0])
    t_alpha = float(res.tvalues[0])
    p_alpha = float(res.pvalues[0])
    return alpha, t_alpha, p_alpha


def rolling_l_period_portfolio_returns(
    weights: Optional[np.ndarray],
    rets_window: pd.DataFrame,
    L: int,
    market_ret: Optional[pd.Series] = None,
) -> np.ndarray:
    """Compute rolling L-day compounded portfolio returns within a window.

    - If weights is None, use market_ret instead (for Active fallback case).
    - Returns are simple compounded L-day returns for each possible L-day block.
    """
    if weights is None:
        if market_ret is None:
            raise ValueError("market_ret required when weights is None")
        series = market_ret.values
        # rolling product of (1+r) over L days -> return
        out = []
        for i in range(0, len(series) - L + 1):
            out.append(np.prod(1.0 + series[i : i + L]) - 1.0)
        return np.array(out)

    # fixed-weight portfolio daily returns
    port_daily = np.dot(rets_window.values, weights)
    out = []
    for i in range(0, len(port_daily) - L + 1):
        out.append(np.prod(1.0 + port_daily[i : i + L]) - 1.0)
    return np.array(out)


def main() -> None:
    # Resolve absolute paths so running from anywhere still works
    here = os.path.abspath(os.path.dirname(__file__))
    stocks_path = os.path.join(here, STOCKS_FILE)
    factors_path = os.path.join(here, FACTORS_FILE)

    # Load data
    prices_raw, factors = load_data(stocks_path, factors_path)

    # Compute daily returns for stocks and index
    stock_rets_all = compute_returns(prices_raw)

    # Locate index column again in returns frame
    idx_cols = [c for c in stock_rets_all.columns if "NIFTY" in c.upper()]
    nifty_col = idx_cols[-1]

    # Align dates across returns and factors (Step 1)
    stock_rets_all, factors = align_common_dates(stock_rets_all, factors)

    # Rolling windows
    windows = build_windows(2009, 2022)

    # Containers for outputs
    rows: List[Dict[str, object]] = []
    var_records: Dict[str, List[float]] = {"GMV": [], "MV": [], "EW": [], "Active": []}
    realized_records: Dict[str, List[float]] = {"GMV": [], "MV": [], "EW": [], "Active": []}
    win_end_dates: List[pd.Timestamp] = []

    for ws in windows:
        # Slice formation and holding periods
        rets_form = slice_calendar(stock_rets_all, ws.formation_start, ws.formation_end)
        rets_hold = slice_calendar(stock_rets_all, ws.holding_start, ws.holding_end)
        fac_form = slice_calendar(factors, ws.formation_start, ws.formation_end)
        fac_hold = slice_calendar(factors, ws.holding_start, ws.holding_end)

        if len(rets_form) < 20 or len(rets_hold) < 20:
            # Skip tiny windows (shouldn't happen with proper data)
            continue

        # Exclude index from stock universe for portfolio construction
        stock_cols = [c for c in rets_form.columns if c != nifty_col]
        # Keep stocks with no missing returns in formation window
        eligible = [c for c in stock_cols if not rets_form[c].isna().any()]
        rets_form_sub = rets_form[eligible]

        # If eligibility is too narrow, fall back to columns with sufficient data by dropping NaNs row-wise
        if rets_form_sub.shape[1] < 5:
            rets_form_sub = rets_form[stock_cols].dropna(axis=1, how="any")

        # If still small, skip window
        if rets_form_sub.shape[1] < 3:
            continue

        # Align the holding window to the chosen columns; we'll drop rows with NaN if any
        rets_hold_sub = rets_hold[rets_form_sub.columns].dropna(how="any")
        nifty_form = rets_form[nifty_col].dropna()
        nifty_hold = rets_hold[nifty_col].dropna()

        # Sample estimates on formation window
        mu_hat = rets_form_sub.mean(axis=0).values  # daily mean (decimals)
        cov_hat = np.cov(rets_form_sub.values, rowvar=False)
        rf_daily = float(fac_form["RF"].mean())  # daily average RF in formation window (decimal)

        # Build weights
        w_gmv = gmv_weights(cov_hat)
        w_mv = tangency_weights(mu_hat, cov_hat, rf_daily)
        w_ew = equal_weight(rets_form_sub.shape[1])

        # Active via alpha significance
        alpha_names: List[str] = []
        for col in rets_form_sub.columns:
            y_excess = rets_form_sub[col] - fac_form["RF"]
            alpha, t_alpha, p_alpha = capm_alpha_pvalue(y_excess.dropna(), fac_form.loc[y_excess.dropna().index, "MF"])  # MF already decimal
            if p_alpha < 0.05 and abs(alpha) > 1e-12:
                alpha_names.append(col)

        if len(alpha_names) == 0:
            w_active: Optional[np.ndarray] = None  # market fallback
        else:
            w_active = equal_weight(len(alpha_names))

        # Holding-period realized returns (no rebalancing)
        L = len(rets_hold_sub)
        # Use only rows we have for holding; if insufficient, skip
        if L < 20:
            continue

        # Daily portfolio returns during holding
        port_gmv_daily = np.dot(rets_hold_sub.values, w_gmv)
        port_mv_daily = np.dot(rets_hold_sub.values, w_mv)
        port_ew_daily = np.dot(rets_hold_sub.values, w_ew)

        if w_active is None:
            # Active = market (index) fallback
            port_active_daily = nifty_hold.loc[rets_hold_sub.index].values
        else:
            sel_cols = alpha_names
            rets_hold_sel = rets_hold[sel_cols].dropna(how="any")
            # Align to longest common within holding
            idx_common = rets_hold_sub.index.intersection(rets_hold_sel.index)
            rets_hold_sel = rets_hold_sel.loc[idx_common]
            # If selection alignment trims too much, fallback to market
            if len(rets_hold_sel) < 20:
                port_active_daily = nifty_hold.loc[rets_hold_sub.index].values
                w_active = None
            else:
                port_active_daily = np.dot(rets_hold_sel.values, w_active)
                # Ensure all daily vectors share same horizon for compounding
                # Re-align others to idx_common to compare apples-to-apples
                port_gmv_daily = pd.Series(port_gmv_daily, index=rets_hold_sub.index).loc[idx_common].values
                port_mv_daily = pd.Series(port_mv_daily, index=rets_hold_sub.index).loc[idx_common].values
                port_ew_daily = pd.Series(port_ew_daily, index=rets_hold_sub.index).loc[idx_common].values
                nifty_hold = nifty_hold.loc[idx_common]
                fac_hold = fac_hold.loc[idx_common]
                L = len(idx_common)

        # Compound to 3M returns
        ret_gmv = compound_simple(port_gmv_daily)
        ret_mv = compound_simple(port_mv_daily)
        ret_ew = compound_simple(port_ew_daily)
        ret_active = compound_simple(port_active_daily)
        ret_nifty = compound_simple(nifty_hold.values)

        # Record window results
        rows.append({
            "window_end": ws.holding_end,
            "GMV": ret_gmv,
            "MV": ret_mv,
            "EW": ret_ew,
            "Active": ret_active,
            "NIFTY50": ret_nifty,
        })

        # Historical VaR (99%) based on formation window with L-day rolls
        # Build L-day rolling returns for each portfolio using formation window
        market_form = nifty_form
        var_port_map: Dict[str, Tuple[Optional[np.ndarray], Optional[pd.DataFrame]]] = {
            "GMV": (w_gmv, rets_form_sub),
            "MV": (w_mv, rets_form_sub),
            "EW": (w_ew, rets_form_sub),
            "Active": (w_active, rets_form if w_active is None else rets_form[alpha_names].dropna(how="any")),
        }

        # For realized holding, use same daily series arrays already built
        realized_map = {
            "GMV": ret_gmv,
            "MV": ret_mv,
            "EW": ret_ew,
            "Active": ret_active,
        }

        for k, (wts, form_df) in var_port_map.items():
            if wts is None:
                # Market fallback — use market for both hist and realized
                l_block = rolling_l_period_portfolio_returns(None, rets_form_sub, L, market_ret=market_form)
            else:
                # Ensure formation DF has the necessary columns (may differ for Active)
                # Drop rows with NaN to avoid partial compounding issues
                form_df2 = form_df.dropna(how="any")
                if form_df2.empty or len(form_df2) < L + 5:
                    # If we cannot estimate, mark as NaN
                    var_records[k].append(np.nan)
                    realized_records[k].append(realized_map[k])
                    continue
                l_block = rolling_l_period_portfolio_returns(wts, form_df2, L)

            if len(l_block) == 0:
                var_records[k].append(np.nan)
            else:
                # VaR definition (positive loss): VaR_pos = - q_0.01(returns), then we plot negative VaR
                q01 = float(np.quantile(l_block, 0.01))
                var_neg = -(-q01)  # equal to q01, typically negative
                var_records[k].append(var_neg)

            realized_records[k].append(realized_map[k])

        win_end_dates.append(ws.holding_end)

    # Build return matrix (n x 5) and write CSV
    if not rows:
        raise RuntimeError("No windows produced results. Check data alignment and file contents.")

    ret_df = pd.DataFrame(rows).sort_values("window_end").reset_index(drop=True)
    out_csv = os.path.join(here, "rolling_3m_returns.csv")
    ret_df[["GMV", "MV", "EW", "Active", "NIFTY50"]].to_csv(out_csv, index=False)

    # Cumulative returns plot (compounding 3M returns sequentially)
    cum = (1.0 + ret_df[["GMV", "MV", "EW", "Active", "NIFTY50"]]).cumprod()
    cum.index = ret_df["window_end"]
    plt.figure(figsize=(11, 6))
    sns.set_style("whitegrid")
    for col in cum.columns:
        plt.plot(cum.index, cum[col], label=col)
    plt.title("Cumulative Returns (3M windows compounded)")
    plt.xlabel("Window End")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(here, "cumulative_returns.png"), dpi=160)
    plt.close()

    # Performance table
    perf = []
    # Annualization factors: 4 windows ≈ 1 year
    windows_per_year = 4.0
    sqrt_f = math.sqrt(windows_per_year)

    for col in ["GMV", "MV", "EW", "Active", "NIFTY50"]:
        r = ret_df[col].values.astype(float)
        # Annualized mean via log compounding of window returns
        log_r = np.log1p(r)
        mean_ann = float(np.expm1(np.nanmean(log_r) * windows_per_year))
        std_win = float(np.nanstd(r, ddof=1))
        # Window Sharpe requires window risk-free. We compute a window RF by compounding daily RF in holding
        # periods; here we approximate with the factors sample if needed. As a simple convention, we set RF=0
        # for Sharpe calculation across 3M windows to avoid noisy alignment, then disclose convention in README.
        # You can switch to a per-window compounded RF by re-computing from fac_hold in the loop above.
        mean_win = float(np.nanmean(r))
        sharpe_win = mean_win / (std_win + 1e-12)
        sharpe_ann = sharpe_win * sqrt_f

        # Information ratio relative to NIFTY50 (standard definition on simple returns)
        if col != "NIFTY50":
            spread = (ret_df[col] - ret_df["NIFTY50"]).values.astype(float)
            mean_spread = float(np.nanmean(spread))
            te_win = float(np.nanstd(spread, ddof=1))
            ir_ann = (mean_spread / (te_win + 1e-12)) * sqrt_f
        else:
            mean_spread_ann = np.nan
            te_win = np.nan
            ir_ann = np.nan

        perf.append({
            "Portfolio": col,
            "Mean_Ann": mean_ann,
            "Std_Win": std_win,
            "Sharpe_Ann": sharpe_ann,
            "InfoRatio_Ann_vs_NIFTY": ir_ann,
        })

    perf_df = pd.DataFrame(perf)
    perf_df.to_csv(os.path.join(here, "performance_table.csv"), index=False)

    # VaR vs realized plots + violations
    var_df = pd.DataFrame({k: pd.Series(v) for k, v in var_records.items()})
    real_df = pd.DataFrame({k: pd.Series(v) for k, v in realized_records.items()})
    var_df.index = ret_df["window_end"][: len(var_df)]
    real_df.index = ret_df["window_end"][: len(real_df)]

    # Count violations: realized < VaR (VaR stored as negative numbers)
    viol_counts = {}
    for k in ["GMV", "MV", "EW", "Active"]:
        aligned = var_df[k].dropna().index.intersection(real_df[k].dropna().index)
        v = var_df.loc[aligned, k]
        r = real_df.loc[aligned, k]
        viol = (r < v).sum()
        viol_counts[k] = int(viol)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    plist = ["GMV", "MV", "EW", "Active"]
    for ax, k in zip(axes.ravel(), plist):
        ax.plot(var_df.index, var_df[k], label=f"VaR 99% (neg)")
        ax.plot(real_df.index, real_df[k], label="Realized 3M Return")
        ax.set_title(f"{k} (violations={viol_counts.get(k, 0)})")
        ax.axhline(0.0, color="k", lw=0.6)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle("Historical VaR (99%) vs Realized Holding Returns")
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(os.path.join(here, "var_vs_realized.png"), dpi=160)
    plt.close()

    print("Done. Files created:")
    print(" - rolling_3m_returns.csv")
    print(" - cumulative_returns.png")
    print(" - performance_table.csv")
    print(" - var_vs_realized.png")


if __name__ == "__main__":
    main()


