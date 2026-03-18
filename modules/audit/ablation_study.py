"""
Ablation Study Framework — Phase 9

Quantifies component importance by measuring performance degradation when
each layer is removed from the system.

The ablation study answers: "How much does each component contribute to
overall performance?" by systematically disabling components and measuring
the IR (Information Ratio) drop.

Methodology:
  1. Measure baseline OOS IR with all components enabled
  2. For each component:
       a. Disable component
       b. Run walk-forward validation
       c. Measure ablated IR
       d. Compute IR drop = baseline_IR - ablated_IR
  3. Rank components by importance (IR drop)

Components Tested:
  - Momentum factor
  - Value factor
  - Quality factor
  - Low Volatility factor
  - Signal orthogonalization
  - EIV correction
  - IC-weighted blending
  - Quadratic TC

Classes
-------
AblationStudy
    Framework for component importance analysis.

References
----------
- Molnar (2020): "Interpretable Machine Learning" (Feature Importance chapter)
- Hooker et al. (2019): "A Benchmark for Interpretability Methods"
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ======================================================================
# Ablation Result
# ======================================================================

@dataclass
class AblationResult:
    """Result of ablating a single component."""
    component: str
    baseline_ir: float
    ablated_ir: float
    ir_drop: float
    importance_pct: float  # (ir_drop / baseline_ir) * 100
    n_steps: int  # Number of walk-forward steps tested


# ======================================================================
# Ablation Study
# ======================================================================

class AblationStudy:
    """
    Phase 9: Component importance via ablation testing.

    Measures performance degradation when components are removed.
    Each component is ablated (disabled) in isolation, and the OOS
    Information Ratio is measured via walk-forward validation.

    The IR drop quantifies component importance:
        Importance = (Baseline_IR - Ablated_IR) / Baseline_IR * 100%

    Higher importance = component is more critical to performance.
    """

    @staticmethod
    def compute_ir(returns: List[float]) -> float:
        """
        Compute Information Ratio from a series of returns.

        IR = mean(returns) / std(returns) * sqrt(12)

        Assumes returns are monthly.

        Parameters
        ----------
        returns : list of float
            Monthly returns.

        Returns
        -------
        float
            Annualized Information Ratio.
        """
        if len(returns) < 2:
            return 0.0

        mean_ret = np.mean(returns)
        std_ret = np.std(returns, ddof=1)

        if std_ret < 1e-12:
            return 0.0

        ir = mean_ret / std_ret * np.sqrt(12)  # Annualize (assumes monthly)
        return float(ir)

    @staticmethod
    def run_ablation(
        prices: pd.DataFrame,
        component_to_ablate: str,
        alpha_fn_factory: Callable,  # Factory that returns alpha_fn given config
        walk_forward_runner: Callable,  # Function that runs walk-forward
        baseline_ir: Optional[float] = None,
    ) -> AblationResult:
        """
        Ablate a single component and measure IR drop.

        Parameters
        ----------
        prices : pd.DataFrame
            Full price history (dates × tickers).
        component_to_ablate : str
            Component name (e.g., "momentum", "orthogonalization", "eiv").
        alpha_fn_factory : callable
            Factory function that creates alpha_fn given config dict.
            Example: alpha_fn = alpha_fn_factory({"momentum": False})
        walk_forward_runner : callable
            Function that runs walk-forward validation and returns results.
            Signature: results = walk_forward_runner(prices, alpha_fn)
        baseline_ir : float, optional
            Pre-computed baseline IR (all components enabled).
            If None, computes baseline automatically.

        Returns
        -------
        AblationResult
            Ablation result with IR drop and importance metrics.
        """
        # Step 1: Compute baseline IR (if not provided)
        if baseline_ir is None:
            logger.info("Computing baseline IR (all components enabled)...")
            alpha_fn_baseline = alpha_fn_factory({})
            results_baseline = walk_forward_runner(prices, alpha_fn_baseline)
            baseline_returns = [r.long_short_return for r in results_baseline]
            baseline_ir = AblationStudy.compute_ir(baseline_returns)
            logger.info("Baseline IR: %.3f", baseline_ir)

        # Step 2: Ablate component
        logger.info("Ablating component: %s", component_to_ablate)
        config_ablated = {component_to_ablate: False}  # Disable component
        alpha_fn_ablated = alpha_fn_factory(config_ablated)

        # Step 3: Run walk-forward with ablated component
        results_ablated = walk_forward_runner(prices, alpha_fn_ablated)
        ablated_returns = [r.long_short_return for r in results_ablated]
        ablated_ir = AblationStudy.compute_ir(ablated_returns)

        # Step 4: Compute IR drop
        ir_drop = baseline_ir - ablated_ir
        importance_pct = (ir_drop / max(abs(baseline_ir), 1e-6)) * 100

        logger.info(
            "Ablated IR: %.3f  |  IR Drop: %.3f  |  Importance: %.1f%%",
            ablated_ir, ir_drop, importance_pct,
        )

        return AblationResult(
            component=component_to_ablate,
            baseline_ir=baseline_ir,
            ablated_ir=ablated_ir,
            ir_drop=ir_drop,
            importance_pct=importance_pct,
            n_steps=len(results_ablated),
        )

    @staticmethod
    def run_full_ablation_suite(
        prices: pd.DataFrame,
        components: List[str],
        alpha_fn_factory: Callable,
        walk_forward_runner: Callable,
    ) -> pd.DataFrame:
        """
        Run ablation study for all components.

        Parameters
        ----------
        prices : pd.DataFrame
            Full price history.
        components : list of str
            Component names to ablate.
        alpha_fn_factory : callable
            Factory function for creating alpha_fn with config.
        walk_forward_runner : callable
            Function for running walk-forward validation.

        Returns
        -------
        pd.DataFrame
            Ablation results sorted by importance (descending).
            Columns: [component, baseline_ir, ablated_ir, ir_drop, importance_pct, n_steps]
        """
        # Compute baseline once
        logger.info("="*60)
        logger.info("ABLATION STUDY: Computing baseline...")
        logger.info("="*60)

        alpha_fn_baseline = alpha_fn_factory({})
        results_baseline = walk_forward_runner(prices, alpha_fn_baseline)
        baseline_returns = [r.long_short_return for r in results_baseline]
        baseline_ir = AblationStudy.compute_ir(baseline_returns)

        logger.info("Baseline IR: %.3f (from %d steps)", baseline_ir, len(results_baseline))

        # Ablate each component
        ablation_results = []

        for component in components:
            logger.info("\n" + "-"*60)
            logger.info("ABLATING: %s", component)
            logger.info("-"*60)

            result = AblationStudy.run_ablation(
                prices,
                component,
                alpha_fn_factory,
                walk_forward_runner,
                baseline_ir=baseline_ir,
            )
            ablation_results.append(result)

        # Convert to DataFrame
        records = [
            {
                "component": r.component,
                "baseline_ir": r.baseline_ir,
                "ablated_ir": r.ablated_ir,
                "ir_drop": r.ir_drop,
                "importance_pct": r.importance_pct,
                "n_steps": r.n_steps,
            }
            for r in ablation_results
        ]

        df = pd.DataFrame(records)

        # Sort by importance (descending)
        df = df.sort_values("importance_pct", ascending=False).reset_index(drop=True)

        logger.info("\n" + "="*60)
        logger.info("ABLATION STUDY COMPLETE")
        logger.info("="*60)
        logger.info("\n%s", df.to_string(index=False))

        return df

    @staticmethod
    def plot_ablation_results(df: pd.DataFrame, save_path: Optional[str] = None):
        """
        Plot ablation study results (bar chart of importance).

        Parameters
        ----------
        df : pd.DataFrame
            Ablation results from run_full_ablation_suite().
        save_path : str, optional
            If provided, save plot to this path. Otherwise, display.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed, skipping plot")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        components = df["component"].tolist()
        importance = df["importance_pct"].tolist()

        ax.barh(components, importance, color="steelblue")
        ax.set_xlabel("Importance (%)", fontsize=12)
        ax.set_ylabel("Component", fontsize=12)
        ax.set_title("Ablation Study: Component Importance", fontsize=14, fontweight="bold")
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            logger.info("Ablation plot saved to %s", save_path)
        else:
            plt.show()


# ======================================================================
# Example Usage
# ======================================================================

if __name__ == "__main__":
    """
    Example: Ablation study for a simple alpha model.

    This example demonstrates the API structure. In practice, you would:
      1. Integrate with WalkForwardEngine
      2. Use AdvancedReturnsModel
      3. Test Phase 9 components (IC-weighting, Ridge, Quadratic TC, etc.)
    """

    # Mock data
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="D")
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    prices = pd.DataFrame(
        np.random.randn(500, 5).cumsum(axis=0) + 100,
        index=dates,
        columns=tickers,
    )

    # Mock alpha function factory
    def alpha_fn_factory(config: dict):
        """
        Create alpha function given config.

        Config keys:
          - momentum: bool (default True)
          - value: bool (default True)
          - orthogonalization: bool (default True)
        """
        use_momentum = config.get("momentum", True)
        use_value = config.get("value", True)

        def alpha_fn(prices_slice):
            if len(prices_slice) < 60:
                return pd.Series(0.0, index=prices_slice.columns)

            signal = pd.Series(0.0, index=prices_slice.columns)

            if use_momentum:
                ret_60d = (prices_slice.iloc[-1] / prices_slice.iloc[-60] - 1)
                signal = signal + ret_60d.fillna(0.0)

            if use_value:
                # Mock value signal (inverse volatility)
                vol = prices_slice.pct_change().std()
                signal = signal + (1.0 / vol).fillna(0.0)

            return signal

        return alpha_fn

    # Mock walk-forward runner
    from modules.alpha.returns_model import WalkForwardEngine, WalkForwardResult

    def walk_forward_runner(prices, alpha_fn):
        """Run walk-forward validation (simplified)."""
        engine = WalkForwardEngine()
        results = engine.run(prices, alpha_fn, train_months=12, test_months=1)
        return results

    # Run ablation study
    components_to_test = ["momentum", "value"]

    ablation_df = AblationStudy.run_full_ablation_suite(
        prices,
        components_to_test,
        alpha_fn_factory,
        walk_forward_runner,
    )

    print("\n" + "="*60)
    print("ABLATION STUDY RESULTS")
    print("="*60)
    print(ablation_df.to_string(index=False))

    # Plot results
    # AblationStudy.plot_ablation_results(ablation_df, save_path="ablation_results.png")
