"""
SystemDiagnostics — Risk Committee Reporting Suite
===================================================

Standalone script that validates the institutional quant redesign by
computing factor exposures, running stress scenarios, and reporting
turnover-adjusted performance metrics.

Usage:
    python diagnostics.py              # synthetic data (no IBKR needed)
    python diagnostics.py --live       # requires IBKR TWS on localhost:7497
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import Settings
from modules.alpha.returns_model import InstitutionalReturnsModel
from modules.risk.optimizer import InstitutionalOptimizer


# ======================================================================
#  FORMATTING HELPERS
# ======================================================================

_W = 62  # report width


def _header(title: str) -> str:
    return f"\n{'=' * _W}\n  {title}\n{'=' * _W}"


def _sub(title: str) -> str:
    return f"\n  --- {title} {'─' * max(1, _W - len(title) - 7)}"


def _row(label: str, value: str, indent: int = 4) -> str:
    pad = _W - indent - len(label) - len(value)
    return f"{' ' * indent}{label}{'.' * max(2, pad)}{value}"


def _table(rows: list[tuple], headers: tuple, indent: int = 4) -> str:
    """Fixed-width table from (col1, col2, ...) tuples."""
    widths = [max(len(str(h)), max(len(str(r[i])) for r in rows))
              for i, h in enumerate(headers)]
    sep = " " * indent + "  ".join("-" * w for w in widths)
    hdr = " " * indent + "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    body = "\n".join(
        " " * indent + "  ".join(str(c).ljust(w) for c, w in zip(r, widths))
        for r in rows
    )
    return f"{hdr}\n{sep}\n{body}"


# ======================================================================
#  SYSTEM DIAGNOSTICS
# ======================================================================

class SystemDiagnostics:
    """
    Risk Committee reporting suite.

    All methods are static and pure — they accept data, compute metrics,
    and return structured results.  The ``run_report`` class method
    orchestrates all sections and prints a formatted terminal report.
    """

    # ==================================================================
    #  1. FACTOR EXPOSURES
    # ==================================================================

    @staticmethod
    def factor_exposures(
        weights: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        alpha: pd.Series,
        value_signal: pd.Series,
        sector_map: dict,
    ) -> dict:
        """
        Compute portfolio factor loadings and sector concentrations.

        Returns
        -------
        dict with keys:
            beta_loading     : portfolio beta (w^T beta)
            momentum_loading : weighted-avg momentum score
            value_loading    : weighted-avg value score
            asset_betas      : pd.Series per-asset betas
            sector_weights   : dict  {sector: portfolio weight}
            sector_active    : dict  {sector: active weight vs benchmark}
            hhi              : Herfindahl concentration index
        """
        tickers = weights.index.tolist()

        # --- Beta ---
        betas = InstitutionalOptimizer._compute_betas(
            returns, market_returns
        ).reindex(tickers).fillna(1.0)
        port_beta = float((weights * betas).sum())

        # --- Momentum loading (weighted-avg alpha score) ---
        alpha_aligned = alpha.reindex(tickers).fillna(0.0)
        mom_loading = float((weights * alpha_aligned).sum())

        # --- Value loading ---
        val_aligned = value_signal.reindex(tickers).fillna(0.0)
        val_loading = float((weights * val_aligned).sum())

        # --- Sector concentrations ---
        bench_sw = InstitutionalOptimizer._benchmark_sector_weights(
            tickers, sector_map
        )
        sector_weights = {}
        for sector in bench_sw:
            sw = sum(
                weights.get(t, 0.0)
                for t in tickers
                if sector_map.get(str(t), "Other") == sector
            )
            sector_weights[sector] = sw

        sector_active = {
            s: sector_weights.get(s, 0.0) - bench_sw.get(s, 0.0)
            for s in bench_sw
        }

        # HHI on asset-level weights
        hhi = float((weights ** 2).sum())

        return {
            "beta_loading": port_beta,
            "momentum_loading": mom_loading,
            "value_loading": val_loading,
            "asset_betas": betas,
            "sector_weights": sector_weights,
            "sector_active": sector_active,
            "bench_sector_weights": bench_sw,
            "hhi": hhi,
        }

    # ==================================================================
    #  2a. STRESS — MARKET SHOCK
    # ==================================================================

    @staticmethod
    def stress_market_shock(
        weights: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        Sigma: np.ndarray,
        shock: float = -0.20,
        vol_multiplier: float = 2.5,
    ) -> dict:
        """
        Simulate a parallel market drop with a volatility spike.

        Model
        -----
        Stressed return per asset:  R_i = beta_i * shock
        Stressed covariance:        Sigma_stressed = vol_mult^2 * Sigma
        (The multiplier applies to the full covariance, modelling both
        a dispersion increase and a correlation spike — conservative.)

        Returns
        -------
        dict with keys:
            portfolio_loss       : expected portfolio loss (%)
            stressed_daily_vol   : 1-day portfolio vol under stress
            stressed_annual_vol  : annualised stressed vol
            var_95_1d            : 1-day 95% VaR (% of portfolio)
            var_99_1d            : 1-day 99% VaR
            top_contributors     : list of (ticker, loss%) top-5 losers
        """
        tickers = weights.index.tolist()
        n = len(tickers)
        w = weights.values

        betas = InstitutionalOptimizer._compute_betas(
            returns, market_returns
        ).reindex(tickers).fillna(1.0).values

        # Expected loss per asset
        stressed_returns = betas * shock
        portfolio_loss = float(w @ stressed_returns)

        # Stressed covariance
        Sigma_stressed = vol_multiplier ** 2 * Sigma
        port_var = float(w @ Sigma_stressed @ w)
        daily_vol = np.sqrt(port_var)
        annual_vol = daily_vol * np.sqrt(252)

        # VaR (parametric Gaussian)
        var_95 = 1.645 * daily_vol
        var_99 = 2.326 * daily_vol

        # Top loss contributors
        asset_losses = w * stressed_returns
        loss_order = np.argsort(asset_losses)
        top5 = [
            (tickers[i], f"{asset_losses[i] * 100:+.2f}%")
            for i in loss_order[:5]
        ]

        # Marginal risk contribution
        mrc = (Sigma_stressed @ w) / max(daily_vol, 1e-12)

        return {
            "portfolio_loss": portfolio_loss,
            "stressed_daily_vol": daily_vol,
            "stressed_annual_vol": annual_vol,
            "var_95_1d": var_95,
            "var_99_1d": var_99,
            "top_contributors": top5,
            "marginal_risk": pd.Series(mrc, index=tickers),
        }

    # ==================================================================
    #  2b. STRESS — MOMENTUM CRASH
    # ==================================================================

    @staticmethod
    def stress_momentum_crash(
        weights: pd.Series,
        alpha: pd.Series,
        spread: float = 0.10,
    ) -> dict:
        """
        Simulate top-momentum decile underperforming bottom decile
        by ``spread`` (default 10%).

        Model
        -----
        Each asset receives a crash return proportional to its momentum
        percentile rank r_i in [0, 1]:

            crash_return_i = spread * (0.5 - r_i)

        So the highest-momentum asset gets  -spread/2  and the lowest
        gets  +spread/2.  Net market impact is zero (pure reversal).

        Returns
        -------
        dict with keys:
            portfolio_loss   : expected P&L under the crash
            quintile_pnl     : dict {Q1..Q5: weighted loss}
            worst_positions  : list of (ticker, loss%) top-5
        """
        tickers = weights.index.tolist()
        alpha_aligned = alpha.reindex(tickers).fillna(0.0)

        # Percentile rank: 1.0 = highest momentum
        ranks = alpha_aligned.rank(pct=True)
        crash_returns = spread * (0.5 - ranks)

        portfolio_loss = float((weights * crash_returns).sum())

        # P&L by quintile
        quintile_pnl = {}
        for q in range(1, 6):
            lo = (q - 1) / 5.0
            hi = q / 5.0
            mask = (ranks > lo) & (ranks <= hi) if q > 1 else (ranks <= hi)
            qw = weights[mask]
            qr = crash_returns[mask]
            quintile_pnl[f"Q{q}"] = float((qw * qr).sum())

        # Worst individual positions
        asset_pnl = weights * crash_returns
        worst5 = asset_pnl.nsmallest(5)
        worst_positions = [
            (t, f"{v * 100:+.2f}%") for t, v in worst5.items()
        ]

        return {
            "portfolio_loss": portfolio_loss,
            "quintile_pnl": quintile_pnl,
            "worst_positions": worst_positions,
        }

    # ==================================================================
    #  2c. STRESS — ALPHA DECAY
    # ==================================================================

    @staticmethod
    def stress_alpha_decay(
        weights: pd.Series,
        alpha: pd.Series,
        returns: pd.DataFrame,
        alpha_history: pd.DataFrame,
        Sigma: np.ndarray,
        ic_haircut: float = 0.50,
    ) -> dict:
        """
        Report IR degradation if the Information Coefficient drops by
        ``ic_haircut`` (default 50%).

        Uses the Fundamental Law:  IR = IC * sqrt(BR)
        so a 50% IC haircut produces a 50% IR haircut.

        Also recomputes expected returns under the reduced IC to show
        the impact on the return forecast magnitude.

        Returns
        -------
        dict with keys:
            current_ic       : estimated IC
            decayed_ic       : IC after haircut
            cs_vol           : cross-sectional volatility
            current_er_range : (min, max) of E[R] at current IC
            decayed_er_range : (min, max) of E[R] at decayed IC
            current_ir       : expected IR (annualised)
            decayed_ir       : expected IR after decay
            ir_degradation   : percentage drop
            breadth          : estimated number of independent bets
        """
        tickers = weights.index.tolist()
        n = len(tickers)
        w = weights.values

        # Current IC
        ic, _, _ = InstitutionalReturnsModel.rolling_ic(alpha_history, returns)
        cs_vol = InstitutionalReturnsModel.cross_sectional_volatility(returns)
        decayed_ic = ic * (1.0 - ic_haircut)

        # Expected returns at both IC levels
        alpha_aligned = alpha.reindex(tickers).fillna(0.0)
        er_current = alpha_aligned * ic * cs_vol
        er_decayed = alpha_aligned * decayed_ic * cs_vol

        # Active risk (vs equal-weight benchmark)
        w_bench = np.ones(n) / n
        w_active = w - w_bench
        active_var = float(w_active @ Sigma @ w_active)
        active_vol = np.sqrt(max(active_var, 1e-16))
        annual_active_vol = active_vol * np.sqrt(252)

        # Expected active return (daily)
        mu_bench = float(er_current.values @ w_bench)
        active_ret_current = float(er_current.values @ w) - mu_bench
        active_ret_decayed = float(er_decayed.values @ w) - mu_bench

        # IR = annualised_active_return / annualised_active_vol
        current_ir = (active_ret_current * 252) / max(annual_active_vol, 1e-12)
        decayed_ir = (active_ret_decayed * 252) / max(annual_active_vol, 1e-12)
        ir_degrade = (
            (1.0 - decayed_ir / current_ir) * 100
            if abs(current_ir) > 1e-12 else 0.0
        )

        # Breadth estimate: IR = IC * sqrt(BR) => BR = (IR / IC)^2
        breadth = (current_ir / max(ic, 1e-6)) ** 2 if abs(current_ir) > 1e-12 else n

        return {
            "current_ic": ic,
            "decayed_ic": decayed_ic,
            "cs_vol": cs_vol,
            "current_er_range": (float(er_current.min()), float(er_current.max())),
            "decayed_er_range": (float(er_decayed.min()), float(er_decayed.max())),
            "current_ir": current_ir,
            "decayed_ir": decayed_ir,
            "ir_degradation": ir_degrade,
            "breadth": breadth,
        }

    # ==================================================================
    #  3. PERFORMANCE METRICS
    # ==================================================================

    @staticmethod
    def performance_metrics(
        weights: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        alpha: pd.Series,
        alpha_history: pd.DataFrame,
        Sigma: np.ndarray,
        w_prev: pd.Series = None,
        kappa: float = 0.005,
    ) -> dict:
        """
        Turnover-adjusted Information Ratio and directional Hit Rate.

        Returns
        -------
        dict with keys:
            gross_ir             : IR before transaction costs
            turnover             : total weight turnover
            tc_drag              : transaction cost drag (annualised)
            net_ir               : IR after turnover deduction
            hit_rate             : fraction of correct directional calls
            hit_rate_n_pairs     : number of (alpha, return) pairs used
            active_risk_annual   : annualised tracking error
            active_share         : sum(|w - w_bench|) / 2
        """
        tickers = weights.index.tolist()
        n = len(tickers)
        w = weights.values

        # --- Active risk ---
        w_bench = np.ones(n) / n
        w_active = w - w_bench
        active_var = float(w_active @ Sigma @ w_active)
        annual_active_vol = np.sqrt(max(active_var, 1e-16)) * np.sqrt(252)

        # --- Expected active return (from current IC-scaled E[R]) ---
        ic, _, _ = InstitutionalReturnsModel.rolling_ic(alpha_history, returns)
        cs_vol = InstitutionalReturnsModel.cross_sectional_volatility(returns)
        alpha_aligned = alpha.reindex(tickers).fillna(0.0)
        er = alpha_aligned * ic * cs_vol

        mu_port = float(er.values @ w)
        mu_bench = float(er.values @ w_bench)
        daily_active_ret = mu_port - mu_bench
        annual_active_ret = daily_active_ret * 252

        # Gross IR
        gross_ir = annual_active_ret / max(annual_active_vol, 1e-12)

        # --- Turnover & TC ---
        if w_prev is not None:
            w_prev_aligned = w_prev.reindex(tickers).fillna(0.0).values
            turnover = float(np.abs(w - w_prev_aligned).sum())
        else:
            turnover = float(np.abs(w - w_bench).sum())  # vs benchmark

        # Annualised TC drag: turnover * kappa * rebalance_frequency
        # Assume weekly rebalance => 52 per year
        annual_tc = turnover * kappa * 52
        net_active_ret = annual_active_ret - annual_tc
        net_ir = net_active_ret / max(annual_active_vol, 1e-12)

        # --- Active share ---
        active_share = float(np.abs(w_active).sum()) / 2.0

        # --- Hit rate from alpha history ---
        hit_rate, n_pairs = SystemDiagnostics._compute_hit_rate(
            alpha_history, returns
        )

        return {
            "gross_ir": gross_ir,
            "turnover": turnover,
            "tc_drag": annual_tc,
            "net_ir": net_ir,
            "hit_rate": hit_rate,
            "hit_rate_n_pairs": n_pairs,
            "active_risk_annual": annual_active_vol,
            "active_share": active_share,
        }

    @staticmethod
    def _compute_hit_rate(
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> tuple:
        """
        Directional hit rate: fraction of assets where sign(alpha)
        matched sign(subsequent return) across all historical snapshots.

        Returns (hit_rate, n_observations).
        """
        if alpha_history.empty or alpha_history.shape[1] < 2:
            return 0.0, 0

        period_returns = (1 + returns).resample("W-FRI").prod() - 1
        period_returns.columns = period_returns.columns.astype(str)

        n_snaps = alpha_history.shape[1]
        n_periods = len(period_returns)
        n_pairs = min(n_snaps, n_periods)

        hits = 0
        total = 0
        for i in range(n_pairs):
            snap = alpha_history.iloc[:, i]
            fwd = period_returns.iloc[-(n_pairs - i)]
            common = snap.dropna().index.intersection(fwd.dropna().index)
            if len(common) < 5:
                continue
            correct = (
                np.sign(snap.loc[common].values)
                == np.sign(fwd.loc[common].values)
            )
            hits += int(correct.sum())
            total += len(common)

        rate = hits / total if total > 0 else 0.0
        return rate, total

    # ==================================================================
    #  REPORT FORMATTER
    # ==================================================================

    @classmethod
    def run_report(
        cls,
        weights: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        alpha: pd.Series,
        value_signal: pd.Series,
        Sigma: np.ndarray,
        alpha_history: pd.DataFrame,
        w_prev: pd.Series = None,
        sector_map: dict = None,
    ) -> None:
        """
        Run all diagnostics and print formatted Risk Committee report.
        """
        if sector_map is None:
            sector_map = Settings.SECTOR_MAP

        tickers = weights.index.tolist()
        n = len(tickers)

        print(_header("RISK COMMITTEE REPORT"))
        print(f"    Universe: {n} assets")
        print(f"    Sum(w): {weights.sum():.4f}")
        print(f"    Active positions: {(weights > 1e-6).sum()}")

        # ==============================================================
        #  1. FACTOR EXPOSURES
        # ==============================================================

        print(_header("1. FACTOR EXPOSURES"))

        exp = cls.factor_exposures(
            weights, returns, market_returns,
            alpha, value_signal, sector_map,
        )

        print(_sub("Factor Loadings"))
        print(_row("Portfolio Beta", f"{exp['beta_loading']:.4f}"))
        print(_row("Active Beta (vs 1.0)", f"{exp['beta_loading'] - 1.0:+.4f}"))
        print(_row("Momentum Loading", f"{exp['momentum_loading']:+.6f}"))
        print(_row("Value Loading", f"{exp['value_loading']:+.6f}"))
        print(_row("HHI (asset-level)", f"{exp['hhi']:.4f}"))
        print(_row("Effective N (1/HHI)", f"{1.0 / max(exp['hhi'], 1e-12):.1f}"))

        print(_sub("Sector Concentrations"))
        sec_rows = []
        for s in sorted(exp["bench_sector_weights"],
                        key=lambda x: abs(exp["sector_active"].get(x, 0)),
                        reverse=True):
            bw = exp["bench_sector_weights"][s]
            pw = exp["sector_weights"].get(s, 0.0)
            aw = exp["sector_active"].get(s, 0.0)
            sec_rows.append((
                s,
                f"{pw:.1%}",
                f"{bw:.1%}",
                f"{aw:+.1%}",
            ))
        print(_table(sec_rows, ("Sector", "Port", "Bench", "Active")))

        # ==============================================================
        #  2. STRESS TESTS
        # ==============================================================

        print(_header("2. STRESS TESTS"))

        # --- 2a. Market Shock ---
        print(_sub("2a. Market Shock: SPX -20%, Vol x2.5"))

        ms = cls.stress_market_shock(
            weights, returns, market_returns, Sigma,
        )
        print(_row("Expected Portfolio Loss", f"{ms['portfolio_loss'] * 100:+.2f}%"))
        print(_row("Stressed Daily Vol", f"{ms['stressed_daily_vol'] * 100:.2f}%"))
        print(_row("Stressed Annual Vol", f"{ms['stressed_annual_vol'] * 100:.1f}%"))
        print(_row("1-day VaR (95%)", f"{ms['var_95_1d'] * 100:.2f}%"))
        print(_row("1-day VaR (99%)", f"{ms['var_99_1d'] * 100:.2f}%"))

        print("\n    Top loss contributors:")
        for ticker, loss in ms["top_contributors"]:
            print(f"      {ticker:8s}  {loss}")

        # --- 2b. Momentum Crash ---
        print(_sub("2b. Momentum Crash: D1-D10 Spread = 10%"))

        mc = cls.stress_momentum_crash(weights, alpha)
        print(_row("Expected Portfolio P&L", f"{mc['portfolio_loss'] * 100:+.3f}%"))

        print("\n    P&L by momentum quintile:")
        for q, pnl in mc["quintile_pnl"].items():
            bar = "+" * max(0, int(pnl * 2000)) + "-" * max(0, int(-pnl * 2000))
            print(f"      {q}: {pnl * 100:+.3f}%  {bar}")

        if mc["worst_positions"]:
            print("\n    Most exposed positions:")
            for ticker, loss in mc["worst_positions"]:
                print(f"      {ticker:8s}  {loss}")

        # --- 2c. Alpha Decay ---
        print(_sub("2c. Alpha Decay: IC Halved"))

        ad = cls.stress_alpha_decay(
            weights, alpha, returns, alpha_history, Sigma,
        )
        print(_row("Current IC", f"{ad['current_ic']:.4f}"))
        print(_row("Decayed IC (50% haircut)", f"{ad['decayed_ic']:.4f}"))
        print(_row("Cross-Sectional Vol", f"{ad['cs_vol']:.6f}"))
        print(_row(
            "E[R] range (current)",
            f"[{ad['current_er_range'][0]:.6f}, {ad['current_er_range'][1]:.6f}]",
        ))
        print(_row(
            "E[R] range (decayed)",
            f"[{ad['decayed_er_range'][0]:.6f}, {ad['decayed_er_range'][1]:.6f}]",
        ))
        print(_row("Expected IR (current)", f"{ad['current_ir']:.3f}"))
        print(_row("Expected IR (decayed)", f"{ad['decayed_ir']:.3f}"))
        print(_row("IR Degradation", f"{ad['ir_degradation']:.1f}%"))
        print(_row("Implied Breadth", f"{ad['breadth']:.0f}"))

        # ==============================================================
        #  3. PERFORMANCE METRICS
        # ==============================================================

        print(_header("3. PERFORMANCE METRICS"))

        pm = cls.performance_metrics(
            weights, returns, market_returns,
            alpha, alpha_history, Sigma, w_prev,
        )

        print(_row("Gross IR (pre-TC)", f"{pm['gross_ir']:.3f}"))
        print(_row("Portfolio Turnover", f"{pm['turnover']:.4f}"))
        print(_row("Annual TC Drag", f"{pm['tc_drag'] * 100:.2f}%"))
        print(_row("Net IR (post-TC)", f"{pm['net_ir']:.3f}"))
        print(_row("Active Risk (annual TE)", f"{pm['active_risk_annual'] * 100:.2f}%"))
        print(_row("Active Share", f"{pm['active_share']:.2%}"))
        print(_row(
            "Hit Rate",
            f"{pm['hit_rate']:.1%} ({pm['hit_rate_n_pairs']} obs)",
        ))

        print(f"\n{'=' * _W}")
        print("  END OF REPORT")
        print(f"{'=' * _W}\n")


# ======================================================================
#  SYNTHETIC DATA GENERATOR
# ======================================================================

def generate_synthetic_data(
    tickers: list = None,
    seed: int = 42,
) -> dict:
    """
    Build realistic synthetic market data for diagnostics validation.

    Returns a dict with every input needed by SystemDiagnostics.run_report.
    """
    if tickers is None:
        tickers = Settings.TICKERS

    np.random.seed(seed)
    sector_map = Settings.SECTOR_MAP
    n = len(tickers)
    dates = pd.date_range("2022-01-03", "2025-12-31", freq="B")
    T = len(dates)

    # --- Market factor ---
    mkt = np.random.normal(0.0004, 0.012, T)
    market_returns = pd.Series(mkt, index=dates, name="SPY")

    # --- Correlated asset returns (factor model) ---
    # Each asset has a true beta, a sector factor, and idiosyncratic noise
    sectors = [sector_map.get(t, "Other") for t in tickers]
    unique_sectors = list(set(sectors))
    sector_factors = {
        s: np.random.normal(0, 0.006, T) for s in unique_sectors
    }

    true_betas = {}
    returns_data = {}
    for i, t in enumerate(tickers):
        b = 0.6 + 0.8 * np.random.rand()
        true_betas[t] = b
        s = sectors[i]
        idio_vol = 0.01 + 0.02 * np.random.rand()
        idio = np.random.normal(0, idio_vol, T)
        returns_data[t] = b * mkt + 0.5 * sector_factors[s] + idio

    returns = pd.DataFrame(returns_data, index=dates)

    # --- Alpha signal (momentum-like with realistic IC ~ 0.05) ---
    # Construct alpha correlated with next-period returns at ~5% IC
    final_returns = returns.iloc[-5:].mean()
    noise = pd.Series(np.random.randn(n) * 0.05, index=tickers)
    alpha = 0.05 * final_returns / max(final_returns.std(), 1e-8) + noise
    alpha = alpha - alpha.mean()  # centre

    # --- Value signal ---
    pe_raw = pd.Series(
        np.random.uniform(5, 40, n), index=tickers
    )
    # Make a few negative (negative earnings)
    pe_raw.iloc[:3] = -np.random.uniform(5, 20, 3)
    from modules.alpha.alpha_engine import AlphaEngine
    value_signal = AlphaEngine.prepare_value_signal(pe_raw, sector_map)

    # --- Covariance ---
    Sigma = InstitutionalOptimizer._estimate_covariance(
        returns.reindex(columns=tickers).fillna(0),
        n_factors=5,
    )

    # --- Alpha history (simulate 20 weekly snapshots) ---
    snapshots = {}
    for j in range(20):
        week_ret = returns.iloc[-(25 - j) * 5: -(24 - j) * 5].mean()
        snap_noise = pd.Series(np.random.randn(n) * 0.04, index=tickers)
        snapshots[f"snap_{j}"] = (
            0.05 * week_ret / max(week_ret.std(), 1e-8) + snap_noise
        )
    alpha_history = pd.DataFrame(snapshots)
    alpha_history.index = alpha_history.index.astype(str)

    # --- Optimal weights via InstitutionalOptimizer ---
    mu = InstitutionalReturnsModel.expected_returns(
        alpha, alpha_history, returns,
    )
    weights = InstitutionalOptimizer.optimize(
        mu=mu,
        returns=returns,
        market_returns=market_returns,
        Sigma=Sigma,
        sector_map=sector_map,
    )

    # --- Previous weights (perturbed for turnover measurement) ---
    w_prev = weights + pd.Series(
        np.random.normal(0, 0.003, n), index=tickers
    )
    w_prev = w_prev.clip(lower=0)
    w_prev = w_prev / w_prev.sum() * weights.sum()

    return {
        "weights": weights,
        "returns": returns,
        "market_returns": market_returns,
        "alpha": alpha,
        "value_signal": value_signal,
        "Sigma": Sigma,
        "alpha_history": alpha_history,
        "w_prev": w_prev,
        "sector_map": sector_map,
    }


# ======================================================================
#  MAIN
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Risk Committee diagnostics report"
    )
    parser.add_argument(
        "--live", action="store_true",
        help="Use live IBKR data (requires TWS on localhost:7497)",
    )
    args = parser.parse_args()

    if args.live:
        print("Live mode not wired yet — run without --live for synthetic.")
        sys.exit(1)

    print("Generating synthetic market data...")
    data = generate_synthetic_data()

    SystemDiagnostics.run_report(**data)


if __name__ == "__main__":
    main()
