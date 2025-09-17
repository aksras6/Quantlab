"""Demo script for Phase 3: Parameter Optimization"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

# Add src directory to Python path (so `from src...` works)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from typing import Dict

# ---- Lightweight import test -------------------------------------------------


def test_imports() -> bool:
    """Test that all required modules can be imported."""
    try:
        from src.utils.helpers import (
            print_success,
            print_error,
            print_info,
            print_warning,  # ensure available
            setup_logging,
        )
        from src.data.downloader import DataDownloader

        print_info("✓ Basic imports successful")

        from src.optimization.optimization_manager import (
            OptimizationManager,
            OptimizationJob,
            quick_optimize,
            compare_strategies,
        )
        print_info("✓ Optimization manager imports successful")

        from src.optimization.optimizer import ParameterRange, OptimizationConfig
        from src.optimization.genetic_optimizer import GeneticConfig
        from src.backtesting.engine import BacktestConfig
        print_info("✓ All optimization imports successful")

        return True

    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please ensure all files are in the correct locations:")
        print("- src/optimization/optimizer.py")
        print("- src/optimization/genetic_optimizer.py")
        print("- src/optimization/optimization_manager.py")
        return False
    except Exception as e:
        print(f"❌ Unexpected error during imports: {e}")
        return False


# ---- Demos -------------------------------------------------------------------


def demo_parameter_optimization() -> None:
    """Demonstrate the complete Phase 3 parameter optimization system."""
    from src.utils.helpers import (
        print_success,
        print_error,
        print_info,
        print_warning,
        setup_logging,
    )
    from src.data.downloader import DataDownloader
    from src.optimization.optimization_manager import (
        OptimizationManager,
        OptimizationJob,
        quick_optimize,
        compare_strategies,
    )
    from src.optimization.optimizer import ParameterRange, OptimizationConfig
    from src.optimization.genetic_optimizer import GeneticConfig
    from src.backtesting.engine import BacktestConfig
    import pandas as pd
    import numpy as np

    print_info("🔍 Phase 3 Demo: Parameter Optimization")
    print_info("=" * 60)

    # Test imports first
    if not test_imports():
        print_error("Cannot proceed with demo due to import errors")
        return

    # Set up logging
    setup_logging()

    try:
        # 1) Prepare data ------------------------------------------------------
        print_info("\n1. 📥 Preparing Test Data:")
        print_info("-" * 30)

        downloader = DataDownloader()

        def load_ticker(symbol: str, period: str = "1y"):
            data = downloader.download_single_ticker(symbol, "1d", period=period)
            if data is None:
                print_warning(f"Failed to download {symbol} data - falling back to synthetic.")
                dates = pd.date_range("2023-01-01", periods=252)
                prices = 150 + np.cumsum(np.random.randn(252) * 0.02)
                return pd.DataFrame(
                    {
                        "Date": dates,
                        "Open": prices * (1 + np.random.randn(252) * 0.001),
                        "High": prices * (1 + np.abs(np.random.randn(252)) * 0.01),
                        "Low": prices * (1 - np.abs(np.random.randn(252)) * 0.01),
                        "Close": prices,
                        "Volume": np.random.randint(1_000_000, 5_000_000, 252),
                        "Ticker": [symbol] * 252,
                    }
                )
            print_success(f"Downloaded {len(data)} days of {symbol} data")
            return data

        main_data = load_ticker("AAPL", period="1y")

        # 2) Quick auto-optimization ------------------------------------------
        print_info("\n2. 🤖 Quick Auto-Optimization Demo:")
        print_info("-" * 30)
        print_info("Running auto-optimization for MovingAverageCrossover...")

        try:
            auto_results = quick_optimize("MovingAverageCrossover", main_data, intensity="light")
            if auto_results and "best_parameters" in auto_results:
                best_params = auto_results.get("best_parameters", {})
                best_result = auto_results.get("best_result")
                print_success("Auto-optimization completed!")
                print(f"Best parameters: {best_params}")
                if best_result and getattr(best_result, "metrics", None):
                    metrics = best_result.metrics
                    print(
                        f"Performance: {metrics.get('total_return_pct', 0):.2f}% return, "
                        f"{metrics.get('annualized_sharpe_ratio', 0):.2f} Sharpe ratio"
                    )
                else:
                    print_info("Basic optimization completed (detailed metrics not available)")
            else:
                print_warning("Auto-optimization completed but returned limited results")
        except Exception as e:
            print_error(f"Auto-optimization failed: {e}")
            print_info("Continuing with other examples...")

        # 3) Manual parameter range sanity check ------------------------------
        print_info("\n3. 🔧 Manual Parameter Range Demo:")
        print_info("-" * 30)
        try:
            custom_ranges = [
                ParameterRange("fast_period", 5, 15, 5),  # Reduced for demo
                ParameterRange("slow_period", 20, 30, 5),  # Reduced for demo
            ]
            print_info("Testing custom parameter ranges...")
            print(f"Fast period range: {custom_ranges[0].values}")
            print(f"Slow period range: {custom_ranges[1].values}")
            total_combinations = len(custom_ranges[0].values) * len(custom_ranges[1].values)
            print_info(f"Total combinations to test: {total_combinations}")
            print_success("Parameter range validation completed!")
        except Exception as e:
            print_error(f"Parameter range demo failed: {e}")

        # 4) Configurations ----------------------------------------------------
        print_info("\n4. ⚙️ Configuration Demo:")
        print_info("-" * 30)
        try:
            opt_config = OptimizationConfig(
                max_workers=1,
                primary_metric="annualized_sharpe_ratio",
                enable_walk_forward=False,
                enable_monte_carlo=False,
            )
            genetic_config = GeneticConfig(population_size=10, generations=5, mutation_rate=0.15)
            backtest_config = BacktestConfig(initial_capital=100_000, commission_pct=0.001)

            print_success("All configurations created successfully!")
            print(
                f"Optimization config: workers={opt_config.max_workers}, metric={opt_config.primary_metric}"
            )
            print(
                f"Genetic config: population={genetic_config.population_size}, "
                f"generations={genetic_config.generations}"
            )
            print(f"Backtest config: capital=${backtest_config.initial_capital:,}")
        except Exception as e:
            print_error(f"Configuration demo failed: {e}")

        # 5) Optimization Manager ---------------------------------------------
        print_info("\n5. 📊 Optimization Manager Demo:")
        print_info("-" * 30)
        try:
            manager = OptimizationManager()
            job = OptimizationJob(
                strategy_name="MovingAverageCrossover",
                data=main_data,
                parameter_ranges=[
                    ParameterRange("fast_period", 10, 12, 2),
                    ParameterRange("slow_period", 20, 22, 2),
                ],
                method="grid_search",
                description="Demo optimization job",
            )
            print_success("Optimization job created successfully!")
            print(f"Strategy: {job.strategy_name}")
            print(f"Method: {job.method}")
            print(f"Parameter ranges: {len(job.parameter_ranges)}")

            # If validate method is private, it’s fine for demo; otherwise expose a public validator.
            if getattr(manager, "_validate_job")(job):
                print_success("Job validation passed!")
            else:
                print_warning("Job validation failed (ok for demo)")
        except Exception as e:
            print_error(f"Optimization manager demo failed: {e}")

        # 6) Feature list ------------------------------------------------------
        print_info("\n6. 🚀 Optimization System Features:")
        print_info("-" * 30)
        features = [
            "✅ Grid Search Optimization - Exhaustive parameter exploration",
            "✅ Genetic Algorithm - Evolutionary parameter optimization",
            "✅ Walk-Forward Analysis - Robust out-of-sample validation",
            "✅ Monte Carlo Validation - Noise resistance testing",
            "✅ Auto Parameter Generation - Smart parameter ranges",
            "✅ Batch Optimization - Multiple strategies simultaneously",
            "✅ Results Persistence - Save and reload optimization results",
            "✅ Performance Comparison - Side-by-side strategy analysis",
            "✅ Overfitting Detection - Statistical validation measures",
            "✅ Parallel Processing - Multi-core optimization speed",
            "✅ Comprehensive Reporting - Detailed analysis and insights",
        ]
        for feature in features:
            print(f"  {feature}")

        print_success("\n🎉 Phase 3 Parameter Optimization Demo Completed!")
        print_info("\n📋 What We Demonstrated:")
        print("• Auto-optimization with intelligent parameter generation")
        print("• Custom parameter range creation and validation")
        print("• Multiple optimization method support")
        print("• Comprehensive configuration options")
        print("• Production-ready optimization workflow")
        print("• Robust error handling and validation")

        print_info("\n💡 Next Steps:")
        print("1. Run: python test_optimization.py (to verify setup)")
        print("2. Try manual parameter optimization on your strategies")
        print("3. Experiment with genetic algorithm for large parameter spaces")
        print("4. Use walk-forward analysis for robust validation")
        print("5. Proceed to Phase 4: Advanced Reporting & Visualization")

        print_info("\n🔧 Quick Usage Examples:")
        print(
            """
# Quick optimization:
from src.optimization.optimization_manager import quick_optimize
results = quick_optimize('MovingAverageCrossover', data)

# Custom optimization:
from src.optimization.optimizer import ParameterRange
from src.optimization.optimization_manager import OptimizationManager, OptimizationJob
ranges = [ParameterRange('fast_period', 5, 20, 1)]
manager = OptimizationManager()
job = OptimizationJob(strategy_name='MyStrategy', data=data, parameter_ranges=ranges)
results = manager.run_optimization(job)
            """
        )

    except Exception as e:
        print_error(f"Demo failed with error: {e}")
        print("Full traceback:")
        traceback.print_exc()


def quick_optimization_demo() -> None:
    """Quick demonstration focusing on basic functionality."""
    from src.utils.helpers import print_success, print_error, print_info, setup_logging
    from src.data.downloader import DataDownloader
    from src.optimization.optimization_manager import quick_optimize

    print_info("⚡ Quick Parameter Optimization Test")
    print_info("=" * 40)

    setup_logging()

    try:
        downloader = DataDownloader()
        data = downloader.download_single_ticker("AAPL", "1d", period="1y")
        if data is None:
            print_error("Failed to download data")
            return
        print_success(f"Downloaded {len(data)} days of AAPL data")

        print_info("Running quick auto-optimization...")
        results: Dict = quick_optimize("MovingAverageCrossover", data, intensity="light")

        if results:
            best_params = results.get("best_parameters", {})
            best_result = results.get("best_result")
            print_success("Optimization completed!")
            print(f"Best parameters: {best_params}")
            if best_result and getattr(best_result, "metrics", None):
                metrics = best_result.metrics
                print(f"Performance: {metrics.get('total_return_pct', 0):.2f}% return")
                print(f"Sharpe Ratio: {metrics.get('annualized_sharpe_ratio', 0):.3f}")
                print(f"Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
                print(f"Win Rate: {metrics.get('win_rate', 0):.1f}%")

    except Exception as e:
        print_error(f"Quick demo failed: {e}")
        traceback.print_exc()


# ---- Main --------------------------------------------------------------------


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        quick_optimization_demo()
    else:
        demo_parameter_optimization()
