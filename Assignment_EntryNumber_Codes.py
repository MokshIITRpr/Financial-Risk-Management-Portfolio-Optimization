#!/usr/bin/env python3
"""
MA634: Financial Risk Management — Assignment Engine (Treynor–Black enabled)

This script builds and backtests four portfolios — GMV, Tangency (mean–variance efficient),
Equal-Weight (EW), and an Active-Alpha portfolio — against NIFTY 50 using a rolling
6-month formation / 3-month holding scheme from 2009–2022. It also estimates and
backtests 99% historical VaR at the 3-month horizon.

Robustness/features:
 - Cleans universe by dropping partially observed stocks and near-constant series.
 - Robust covariance preprocessing (remove NaN/Inf, symmetrize, clip eigenvalues, add ridge).
 - Robust pseudo-inverse with adaptive ridge (safe_pinv).
 - Active sleeve built Treynor–Black style (w0_i = alpha_i / sigma2_ei), combined with market.
 - Safe indexing / alignment for VaR and returns.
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
import warnings

# Optionally filter harmless runtime warnings if desired (keeps output cleaner)
# warnings.filterwarnings("ignore", category=RuntimeWarning)

# -------------------------------
# User-editable file names
# -------------------------------
STOCKS_FILE = "Stocks_data.csv"                # provided daily prices (levels)
FACTORS_FILE = "market_Factor_risk_Free.csv"   # MF (percent), RF (decimal)


# -------------------------------
# Helper utilities
# -------------------------------
def _to_datetime_series(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce", dayfirst=True)
    if dt.isna().mean() > 0.3:
        dt = pd.to_datetime(series, errors="coerce", dayfirst=False)
    return dt


def compound_simple(returns: np.ndarray) -> float:
    return float(np.prod(1.0 + returns) - 1.0) if len(returns) > 0 else float("nan")


def series_compound_Ldays(series: np.ndarray, L: int) -> np.ndarray:
    out = []
    for i in range(0, len(series) - L + 1):
        out.append(np.prod(1.0 + series[i : i + L]) - 1.0)
    return np.array(out)


def clean_universe(prices: pd.DataFrame, max_missing_frac: float = 0.0) -> pd.DataFrame:
    """
    Remove stocks with > max_missing_frac fraction of missing prices over the full sample,
    and drop any series that are constant (zero-return std). By default max_missing_frac=0.0
    means we drop any stock that has any missing observation in the whole CSV period.
    """
    prices_clean = prices.copy()
    n_rows = len(prices_clean)
    missing_frac = prices_clean.isna().sum(axis=0) / float(max(1, n_rows))
    keep_cols = missing_frac[missing_frac <= max_missing_frac].index.tolist()

    # Always keep the index (NIFTY) column if present
    idx_cols = [c for c in prices_clean.columns if "NIFTY" in c.upper()]
    for idx in idx_cols:
        if idx not in keep_cols:
            keep_cols.append(idx)

    prices_clean = prices_clean.loc[:, [c for c in keep_cols if c in prices_clean.columns]]

    # Remove any columns that are constant across time (std of returns = 0)
    rets = prices_clean.pct_change()
    rets_std = rets.std(axis=0, ddof=1, skipna=True)
    nonconstant = rets_std[rets_std > 1e-12].index.tolist()

    # Ensure we keep the index column even if it's flagged constant (unlikely)
    nonconstant = list(dict.fromkeys(nonconstant + [c for c in idx_cols if c in prices_clean.columns]))

    prices_clean = prices_clean.loc[:, [c for c in prices_clean.columns if c in nonconstant]]

    return prices_clean


def safe_pinv(mat: np.ndarray, ridge: float = 1e-8, max_iters: int = 6, cond_threshold: float = 1e12) -> np.ndarray:
    """Robust pseudo-inverse with adaptive ridge regularization."""
    m = np.array(mat, dtype=float, copy=True)

    if not np.isfinite(m).all():
        m = np.where(np.isfinite(m), m, 0.0)
        ridge = max(ridge, 1e-6)

    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        return linalg.pinv(m)

    cur_ridge = float(ridge)
    inv = None
    for _ in range(max_iters):
        try:
            reg = m + cur_ridge * np.eye(m.shape[0], dtype=float)
            inv = linalg.pinv(reg)
            cond = np.linalg.cond(reg)
            if np.isfinite(cond) and cond < cond_threshold and np.isfinite(inv).all():
                return inv
            cur_ridge *= 10.0
        except Exception:
            cur_ridge *= 10.0
            continue

    inv = np.linalg.pinv(m)
    if not np.isfinite(inv).all():
        n = m.shape[0]
        diag = np.diag(m)
        diag_safe = np.where(np.isfinite(diag) & (np.abs(diag) > 1e-12), diag, 1e-6)
        return np.diag(1.0 / diag_safe)
    return inv


def safe_cov_preprocess(cov: np.ndarray, min_eig: float = 1e-8, ridge: float = 1e-8) -> np.ndarray:
    """
    Preprocess covariance matrix:
     - cast to float, replace NaN/Inf with small finite numbers,
     - symmetrize,
     - clip eigenvalues to min_eig (make PSD),
     - add tiny ridge for numerical stability.
    Returns a well-conditioned covariance matrix.
    """
    A = np.array(cov, dtype=float, copy=True)

    # Replace NaN/Inf with conservative finite numbers
    if not np.isfinite(A).all():
        A = np.nan_to_num(A, nan=0.0, posinf=1e6, neginf=-1e6)

    # Symmetrize
    A = 0.5 * (A + A.T)

    # Try eigen-decomposition to enforce PSD
    try:
        eigvals, eigvecs = np.linalg.eigh(A)
        # Clip eigenvalues to min_eig to ensure positive definiteness
        eigvals_clipped = np.clip(eigvals, min_eig, None)
        A = (eigvecs * eigvals_clipped) @ eigvecs.T
    except Exception:
        # Fallback: add ridge to diagonal if eigh fails
        A = A + ridge * np.eye(A.shape[0], dtype=float)

    # Final tiny ridge
    A = A + ridge * np.eye(A.shape[0], dtype=float)

    # Ensure symmetry again
    A = 0.5 * (A + A.T)

    # If anything non-finite remains, replace with small identity
    if not np.isfinite(A).all():
        n = A.shape[0]
        A = np.eye(n, dtype=float) * max(np.nanmedian(np.diag(A[np.isfinite(np.diag(A))])) if np.isfinite(A).any() else 1e-6, 1e-6)

    return A


def gmv_weights(cov: np.ndarray) -> np.ndarray:
    """Global Minimum Variance weights under sum(weights)=1 (no other constraints)."""
    try:
        inv_cov = safe_pinv(cov)
        ones = np.ones((cov.shape[0], 1), dtype=float)
        numer = inv_cov @ ones
        denom_arr = ones.T @ inv_cov @ ones
        try:
            denom = float(denom_arr.item())
        except Exception:
            denom = float(np.asarray(denom_arr).ravel()[0])
        if not np.isfinite(denom) or abs(denom) < 1e-16:
            return equal_weight(cov.shape[0])
        w = (numer / denom).ravel()
        if not np.isfinite(w).all():
            return equal_weight(cov.shape[0])
        return w
    except Exception:
        return equal_weight(cov.shape[0])


def tangency_weights(mu: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    """Tangency portfolio normalized to sum to 1, fallback to GMV if unstable."""
    try:
        inv_cov = safe_pinv(cov)
        ones = np.ones_like(mu, dtype=float)
        targ = mu - rf * ones
        if not np.isfinite(targ).all():
            return gmv_weights(cov)
        k = inv_cov @ targ
        if not np.isfinite(k).all():
            return gmv_weights(cov)
        s = float(np.sum(k))
        if abs(s) < 1e-12 or not np.isfinite(s):
            return gmv_weights(cov)
        w = (k / s).ravel()
        if not np.isfinite(w).all():
            return gmv_weights(cov)
        return w
    except Exception:
        return gmv_weights(cov)


def equal_weight(n: int) -> np.ndarray:
    return np.ones(n) / float(n)


@dataclass
class WindowSpec:
    formation_start: pd.Timestamp
    formation_end: pd.Timestamp
    holding_start: pd.Timestamp
    holding_end: pd.Timestamp


def build_windows(start_year: int = 2009, end_year: int = 2022) -> List[WindowSpec]:
    windows: List[WindowSpec] = []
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
        current = current + pd.DateOffset(months=3)
    return windows


def load_data(stocks_path: str, factors_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    prices_raw = pd.read_csv(stocks_path)
    date_col = [c for c in prices_raw.columns if c.lower().startswith("date") or c.lower().startswith("dates")]
    if not date_col:
        raise ValueError("Could not find 'Date' column in stocks file.")
    date_col = date_col[0]
    prices_raw[date_col] = _to_datetime_series(prices_raw[date_col])
    prices_raw = prices_raw.dropna(subset=[date_col])
    prices_raw = prices_raw.set_index(date_col).sort_index()
    for c in prices_raw.columns:
        prices_raw[c] = pd.to_numeric(prices_raw[c], errors="coerce")
    idx_cols = [c for c in prices_raw.columns if "NIFTY" in c.upper()]
    if not idx_cols:
        raise ValueError("Could not find NIFTY index column in stocks file.")
    nifty_col = idx_cols[-1]
    prices_raw = clean_universe(prices_raw, max_missing_frac=0.0)
    idx_cols_left = [c for c in prices_raw.columns if "NIFTY" in c.upper()]
    if not idx_cols_left:
        raise ValueError("NIFTY index column removed by cleaning. Check input data.")
    nifty_col = idx_cols_left[-1]

    factors = pd.read_csv(factors_path)
    if "Date" not in factors.columns:
        f_date_col = [c for c in factors.columns if c.lower() == "date"]
        if not f_date_col:
            raise ValueError("Could not find 'Date' in factors file.")
        factors = factors.rename(columns={f_date_col[0]: "Date"})
    factors["Date"] = _to_datetime_series(factors["Date"]).dt.normalize()
    factors = factors.dropna(subset=["Date"]).set_index("Date").sort_index()
    if "MF" not in factors.columns or "RF" not in factors.columns:
        raise ValueError("Factors file must contain columns 'MF' and 'RF'.")
    factors["MF"] = pd.to_numeric(factors["MF"], errors="coerce") / 100.0
    factors["RF"] = pd.to_numeric(factors["RF"], errors="coerce")
    return prices_raw, factors


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    rets = prices.pct_change().dropna(how="all")
    return rets


def align_common_dates(stock_rets: pd.DataFrame, factors: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    common = stock_rets.index.intersection(factors.index)
    stock_rets = stock_rets.loc[common].sort_index()
    factors = factors.loc[common].sort_index()
    return stock_rets, factors


def slice_calendar(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index <= end)]


def capm_alpha_pvalue(y_excess: pd.Series, mf: pd.Series) -> Tuple[float, float, float]:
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
    if weights is None:
        if market_ret is None:
            raise ValueError("market_ret required when weights is None")
        series = market_ret.values
        return series_compound_Ldays(series, L)
    port_daily = np.dot(rets_window.values, weights)
    return series_compound_Ldays(port_daily, L)


def safe_quantile(arr: np.ndarray, q: float) -> Optional[float]:
    """Return quantile or None if arr empty/invalid."""
    if arr is None or len(arr) == 0:
        return None
    try:
        return float(np.quantile(arr, q))
    except Exception:
        return None


def main() -> None:
    here = os.path.abspath(os.path.dirname(__file__))
    stocks_path = os.path.join(here, STOCKS_FILE)
    factors_path = os.path.join(here, FACTORS_FILE)

    prices_raw, factors = load_data(stocks_path, factors_path)
    stock_rets_all = compute_returns(prices_raw)

    idx_cols = [c for c in stock_rets_all.columns if "NIFTY" in c.upper()]
    if not idx_cols:
        raise RuntimeError("NIFTY index missing after cleaning/returns. Check input data.")
    nifty_col = idx_cols[-1]

    stock_rets_all, factors = align_common_dates(stock_rets_all, factors)
    windows = build_windows(2009, 2022)

    rows: List[Dict[str, object]] = []
    var_records: Dict[str, List[float]] = {"GMV": [], "MV": [], "EW": [], "Active": []}
    realized_records: Dict[str, List[float]] = {"GMV": [], "MV": [], "EW": [], "Active": []}
    win_end_dates: List[pd.Timestamp] = []

    for ws in windows:
        rets_form = slice_calendar(stock_rets_all, ws.formation_start, ws.formation_end)
        rets_hold = slice_calendar(stock_rets_all, ws.holding_start, ws.holding_end)
        fac_form = slice_calendar(factors, ws.formation_start, ws.formation_end)
        fac_hold = slice_calendar(factors, ws.holding_start, ws.holding_end)

        if len(rets_form) < 20 or len(rets_hold) < 20:
            continue

        stock_cols = [c for c in rets_form.columns if c != nifty_col]
        rets_form_sub = rets_form[stock_cols].dropna(axis=1, how="any")

        # Remove near-constant series
        stds = rets_form_sub.std(axis=0, ddof=1, skipna=True)
        non_const_cols = stds[stds > 1e-12].index.tolist()
        rets_form_sub = rets_form_sub[non_const_cols]
        if rets_form_sub.shape[1] < 3:
            continue

        rets_hold_sub = rets_hold[rets_form_sub.columns].dropna(how="any")
        nifty_form = rets_form[nifty_col].dropna()
        nifty_hold = rets_hold[nifty_col].dropna()

        mu_hat = rets_form_sub.mean(axis=0).values
        cov_hat = np.cov(rets_form_sub.values, rowvar=False)

        # --- PREPROCESS COVARIANCE for numerical stability ---
        cov_hat = safe_cov_preprocess(cov_hat, min_eig=1e-8, ridge=1e-8)

        rf_daily = float(fac_form["RF"].mean()) if "RF" in fac_form.columns else 0.0

        # Passive portfolios (weights validated and labeled)
        w_gmv = gmv_weights(cov_hat)
        w_mv = tangency_weights(mu_hat, cov_hat, rf_daily)
        w_ew = equal_weight(rets_form_sub.shape[1])

        n_assets = rets_form_sub.shape[1]

        def _validate_and_normalize(w: np.ndarray, n: int) -> np.ndarray:
            if not isinstance(w, np.ndarray):
                w = np.asarray(w, dtype=float)
            if w.ndim > 1:
                w = w.ravel()
            if w.size != n:
                return equal_weight(n)
            if not np.isfinite(w).all():
                w = np.where(np.isfinite(w), w, 0.0)
            s = float(np.sum(w))
            if abs(s) < 1e-12:
                return equal_weight(n)
            w = w / s
            if not np.isfinite(w).all():
                return equal_weight(n)
            return w

        w_gmv = _validate_and_normalize(w_gmv, n_assets)
        w_mv = _validate_and_normalize(w_mv, n_assets)
        w_ew = _validate_and_normalize(w_ew, n_assets)

        w_gmv_s = pd.Series(w_gmv, index=rets_form_sub.columns)
        w_mv_s = pd.Series(w_mv, index=rets_form_sub.columns)
        w_ew_s = pd.Series(w_ew, index=rets_form_sub.columns)

        # ---------------------------
        # Active sleeve (Treynor-Black)
        # ---------------------------
        selected: List[str] = []
        alpha_map: Dict[str, float] = {}
        beta_map: Dict[str, float] = {}
        sigma2_map: Dict[str, float] = {}

        for col in rets_form_sub.columns:
            y_excess_full = rets_form_sub[col] - fac_form["RF"]
            y_excess = y_excess_full.dropna()
            mf_for_y = fac_form.loc[y_excess.index, "MF"]

            if len(y_excess) < 10:
                continue

            X = sm.add_constant(mf_for_y.values)
            model = sm.OLS(y_excess.values, X, missing="drop")
            res = model.fit()

            alpha = float(res.params[0])
            p_alpha = float(res.pvalues[0])
            beta = float(res.params[1]) if len(res.params) > 1 else 0.0
            sigma2 = float(res.mse_resid) if hasattr(res, "mse_resid") else float(np.var(res.resid, ddof=0))
            sigma2 = max(sigma2, 1e-12)

            if p_alpha < 0.05 and abs(alpha) > 1e-12:
                selected.append(col)
                alpha_map[col] = alpha
                beta_map[col] = beta
                sigma2_map[col] = sigma2

        is_tb_active = len(selected) > 0

        # TB placeholders
        w_sleeve_unit: Optional[np.ndarray] = None
        w0A = 0.0
        betaA = 0.0
        alphaA = 0.0
        sigma2_eA = 0.0
        wstarA = 0.0
        wstarM = 1.0
        final_active_asset_weights: Optional[np.ndarray] = None

        if is_tb_active:
            w0_vec = np.array([alpha_map[t] / sigma2_map[t] for t in selected], dtype=float)
            if not np.isfinite(w0_vec).all() or np.allclose(w0_vec, 0.0):
                w_sleeve_unit = equal_weight(len(selected))
            else:
                total_w0 = float(np.sum(w0_vec))
                if abs(total_w0) < 1e-12:
                    w_sleeve_unit = equal_weight(len(selected))
                else:
                    w_sleeve_unit = w0_vec / total_w0
                    if not np.isfinite(w_sleeve_unit).all():
                        w_sleeve_unit = equal_weight(len(selected))

            alphas_arr = np.array([alpha_map[t] for t in selected], dtype=float)
            betas_arr = np.array([beta_map[t] for t in selected], dtype=float)
            sigma2_arr = np.array([sigma2_map[t] for t in selected], dtype=float)

            alphaA = float(np.sum(w_sleeve_unit * alphas_arr))
            sigma2_eA = float(np.sum((w_sleeve_unit ** 2) * sigma2_arr))
            sigma2_eA = max(sigma2_eA, 1e-12)

            market_excess = nifty_form - fac_form.loc[nifty_form.index, "RF"] if len(nifty_form) > 0 else np.array([])
            if len(market_excess) < 5:
                E_RM = float(np.nanmean(market_excess)) if len(market_excess) > 0 else 0.0
                sigma2_M = float(np.nanvar(market_excess, ddof=0)) if len(market_excess) > 0 else 1e-6
            else:
                E_RM = float(np.nanmean(market_excess))
                sigma2_M = float(np.nanvar(market_excess, ddof=0))
            sigma2_M = max(sigma2_M, 1e-12)

            w0A = (alphaA / sigma2_eA) * (E_RM / sigma2_M) if sigma2_eA > 0 and sigma2_M > 0 else 0.0
            betaA = float(np.sum(w_sleeve_unit * betas_arr))

            denom_adj = 1.0 + (1.0 - betaA) * w0A
            if not np.isfinite(denom_adj) or abs(denom_adj) < 1e-12:
                wstarA = 0.0
            else:
                wstarA = float(w0A / denom_adj)
            if not np.isfinite(wstarA):
                wstarA = 0.0
            wstarA = float(np.clip(wstarA, -10.0, 10.0))
            wstarM = 1.0 - wstarA
            final_active_asset_weights = (wstarA * w_sleeve_unit).astype(float)

        # ---------------------------
        # Holding-period realized returns
        # ---------------------------
        L = len(rets_hold_sub)
        if L < 20:
            continue

        # Use labeled .dot() with alignment for safety
        rets_hold_aligned = rets_hold_sub.reindex(columns=rets_form_sub.columns).dropna(how="any")

        if rets_hold_aligned.shape[1] != n_assets or len(rets_hold_aligned) < 1:
            try:
                port_gmv_daily = np.dot(rets_hold_sub.values, w_gmv_s.values)
                port_mv_daily = np.dot(rets_hold_sub.values, w_mv_s.values)
                port_ew_daily = np.dot(rets_hold_sub.values, w_ew_s.values)
            except Exception:
                port_gmv_daily = nifty_hold.loc[rets_hold_sub.index].values
                port_mv_daily = nifty_hold.loc[rets_hold_sub.index].values
                port_ew_daily = nifty_hold.loc[rets_hold_sub.index].values
        else:
            port_gmv_daily = rets_hold_aligned.dot(w_gmv_s).values
            port_mv_daily = rets_hold_aligned.dot(w_mv_s).values
            port_ew_daily = rets_hold_aligned.dot(w_ew_s).values

        # small sanity fallback
        if not (len(port_gmv_daily) > 0 and np.isfinite(port_gmv_daily).all()):
            port_gmv_daily = nifty_hold.loc[rets_hold_sub.index].values
        if not (len(port_mv_daily) > 0 and np.isfinite(port_mv_daily).all()):
            port_mv_daily = nifty_hold.loc[rets_hold_sub.index].values
        if not (len(port_ew_daily) > 0 and np.isfinite(port_ew_daily).all()):
            port_ew_daily = nifty_hold.loc[rets_hold_sub.index].values

        # Active daily returns
        if (not is_tb_active) or final_active_asset_weights is None:
            port_active_daily = nifty_hold.loc[rets_hold_sub.index].values
        else:
            sel_cols = selected
            rets_hold_sel = rets_hold[sel_cols].dropna(how="any")
            idx_common = rets_hold_sub.index.intersection(rets_hold_sel.index)
            rets_hold_sel = rets_hold_sel.loc[idx_common]

            nifty_hold_aligned = nifty_hold.loc[idx_common]

            if len(rets_hold_sel) < 20:
                port_active_daily = nifty_hold.loc[rets_hold_sub.index].values
            else:
                sleeve_daily = np.dot(rets_hold_sel.values, final_active_asset_weights)
                port_active_daily = (wstarM * nifty_hold_aligned.values) + sleeve_daily

                port_gmv_daily = pd.Series(port_gmv_daily, index=rets_hold_sub.index).loc[idx_common].values
                port_mv_daily = pd.Series(port_mv_daily, index=rets_hold_sub.index).loc[idx_common].values
                port_ew_daily = pd.Series(port_ew_daily, index=rets_hold_sub.index).loc[idx_common].values
                nifty_hold_aligned = nifty_hold_aligned.loc[idx_common]
                fac_hold = fac_hold.loc[idx_common]
                L = len(idx_common)

        ret_gmv = compound_simple(port_gmv_daily)
        ret_mv = compound_simple(port_mv_daily)
        ret_ew = compound_simple(port_ew_daily)
        ret_active = compound_simple(port_active_daily)
        ret_nifty = compound_simple(nifty_hold.loc[rets_hold_sub.index].values)

        rows.append({
            "window_end": ws.holding_end,
            "GMV": ret_gmv,
            "MV": ret_mv,
            "EW": ret_ew,
            "Active": ret_active,
            "NIFTY50": ret_nifty,
        })

        # ---------------------------
        # Historical VaR (99%) based on formation window with L-day rolls
        # ---------------------------
        market_form = nifty_form

        var_port_map: Dict[str, Tuple[Optional[np.ndarray], Optional[pd.DataFrame]]] = {
            "GMV": (w_gmv_s.values, rets_form_sub),
            "MV": (w_mv_s.values, rets_form_sub),
            "EW": (w_ew_s.values, rets_form_sub),
            "Active": (None, None),
        }

        for k, (wts, form_df) in var_port_map.items():
            if wts is None:
                var_records[k].append(np.nan)
                realized_records[k].append({"GMV": ret_gmv, "MV": ret_mv, "EW": ret_ew, "Active": ret_active}[k])
                continue

            form_df2 = form_df.dropna(how="any")
            if form_df2.empty or len(form_df2) < L + 5:
                var_records[k].append(np.nan)
                realized_records[k].append({"GMV": ret_gmv, "MV": ret_mv, "EW": ret_ew}[k])
                continue

            l_block = rolling_l_period_portfolio_returns(wts, form_df2, L)
            if len(l_block) == 0:
                var_records[k].append(np.nan)
            else:
                q01 = safe_quantile(l_block, 0.01)
                var_neg = -(-q01) if q01 is not None else np.nan
                var_records[k].append(var_neg)
            realized_records[k].append({"GMV": ret_gmv, "MV": ret_mv, "EW": ret_ew}[k])

        # Active VaR
        if (not is_tb_active) or final_active_asset_weights is None:
            l_block_active = rolling_l_period_portfolio_returns(None, rets_form_sub, L, market_ret=market_form)
        else:
            form_df_sel = rets_form[selected].dropna(how="any")
            idx_common_form = market_form.index.intersection(form_df_sel.index)
            form_df_sel = form_df_sel.loc[idx_common_form]
            market_form_aligned = market_form.loc[idx_common_form]

            if form_df_sel.empty or len(form_df_sel) < L + 5:
                l_block_active = np.array([])
            else:
                combined_daily_form = (wstarM * market_form_aligned.values) + np.dot(form_df_sel.values, final_active_asset_weights)
                l_block_active = series_compound_Ldays(combined_daily_form, L)

        if len(l_block_active) == 0:
            var_records["Active"].append(np.nan)
        else:
            q01 = safe_quantile(l_block_active, 0.01)
            var_neg = -(-q01) if q01 is not None else np.nan
            var_records["Active"].append(var_neg)
        realized_records["Active"].append(ret_active)

        win_end_dates.append(ws.holding_end)

    # Build return matrix and write CSV
    if not rows:
        raise RuntimeError("No windows produced results. Check data alignment and file contents.")

    ret_df = pd.DataFrame(rows).sort_values("window_end").reset_index(drop=True)
    out_csv = os.path.join(here, "rolling_3m_returns.csv")
    ret_df[["GMV", "MV", "EW", "Active", "NIFTY50"]].to_csv(out_csv, index=False)

    # Robust indexing for var/real dfs
    var_df = pd.DataFrame({k: pd.Series(v) for k, v in var_records.items()})
    real_df = pd.DataFrame({k: pd.Series(v) for k, v in realized_records.items()})
    win_idx = pd.Index(win_end_dates)

    def _align_index(df: pd.DataFrame, win_idx: pd.Index) -> pd.DataFrame:
        if df.empty:
            return df
        n = len(df)
        m = len(win_idx)
        if m >= n:
            df.index = win_idx[:n]
            return df
        if m > 0:
            pad = [win_idx[-1]] * (n - m)
        else:
            pad = [pd.NaT] * (n - m)
        new_idx = pd.Index(list(win_idx) + pad)
        df.index = new_idx[:n]
        return df

    var_df = _align_index(var_df, win_idx)
    real_df = _align_index(real_df, win_idx)

    # Cumulative returns plot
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
    windows_per_year = 4.0
    sqrt_f = math.sqrt(windows_per_year)

    for col in ["GMV", "MV", "EW", "Active", "NIFTY50"]:
        r = ret_df[col].values.astype(float)
        log_r = np.log1p(r)
        mean_ann = float(np.expm1(np.nanmean(log_r) * windows_per_year))
        std_win = float(np.nanstd(r, ddof=1))
        mean_win = float(np.nanmean(r))
        sharpe_win = mean_win / (std_win + 1e-12)
        sharpe_ann = sharpe_win * sqrt_f

        if col != "NIFTY50":
            spread = (ret_df[col] - ret_df["NIFTY50"]).values.astype(float)
            mean_spread = float(np.nanmean(spread))
            te_win = float(np.nanstd(spread, ddof=1))
            ir_ann = (mean_spread / (te_win + 1e-12)) * sqrt_f
        else:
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
    viol_counts = {}
    for k in ["GMV", "MV", "EW", "Active"]:
        aligned = var_df[k].dropna().index.intersection(real_df[k].dropna().index)
        v = var_df.loc[aligned, k]
        r = real_df.loc[aligned, k]
        viol = (r < v).sum()
        viol_counts[k] = int(viol)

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
