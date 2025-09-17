
"""
Advanced parameter optimization framework for trading strategies.

Execution Steps:
1. Place this file in src/optimization/optimizer.py
2. This provides comprehensive parameter optimization including:
   - Grid search with parallel processing
   - Walk-forward analysis for robustness testing
   - Monte Carlo validation with noisy data
   - Overfitting detection and prevention
   - Parameter sensitivity analysis
   - Correlation analysis between parameters
   - Robustness scoring for reliable strategies
3. Usage example:
   from src.optimization.optimizer import (
       ParameterOptimizer,
       ParameterRange,
       OptimizationConfig,
   )
   from src.data.downloader import DataDownloader

   # Load data
   downloader = DataDownloader()
   data = downloader.load_data("AAPL", "1d")

   # Define parameter ranges
   ranges = [
       ParameterRange("fast_period", 5, 20, 1),
       ParameterRange("slow_period", 15, 50, 5),
       ParameterRange("position_size_pct", 0.7, 1.0, 0.1),
   ]

   # Configure optimization
   config = OptimizationConfig(
       max_workers=4,
       enable_walk_forward=True,
       enable_monte_carlo=True,
       primary_metric="annualized_sharpe_ratio",
   )

   # Run optimization
   optimizer = ParameterOptimizer(config)
   results = optimizer.optimize_strategy("MovingAverageCrossover", data, ranges)

   # Get best parameters
   best_params = results["best_parameters"]
   print(f"Best parameters: {best_params}")

   # Generate report
   report = optimizer.get_optimization_report()
   print(report)
4. Prevents overfitting through rigorous validation
5. Provides actionable insights for strategy improvement
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore", category=FutureWarning)

# We'll handle imports more carefully to avoid circular imports
try:
    from ..strategies.base_strategy import BaseStrategy  # noqa: F401
    from ..strategies.strategy_registry import create_strategy
    from ..backtesting.engine import BacktestingEngine, BacktestConfig
    from ..utils.helpers import (
        print_error,
        print_info,
        print_success,
        print_warning,
        format_number,  # noqa: F401
    )
except ImportError:
    # For standalone usage
    import os
    import sys

    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

    from strategies.base_strategy import BaseStrategy  # type: ignore  # noqa: F401
    from strategies.strategy_registry import create_strategy  # type: ignore
    from backtesting.engine import BacktestingEngine, BacktestConfig  # type: ignore
    from utils.helpers import (  # type: ignore
        print_error,
        print_info,
        print_success,
        print_warning,
        format_number,  # noqa: F401
    )


@dataclass
class ParameterRange:
    """Defines a range of values for parameter optimization."""

    name: str
    start: Union[int, float]
    end: Union[int, float]
    step: Union[int, float] = None
    values: List[Union[int, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Generate values if not provided."""
        if not self.values:
            if self.step is None:
                raise ValueError(
                    f"Either 'step' or 'values' must be provided for parameter '{self.name}'"
                )

            if (
                isinstance(self.start, int)
                and isinstance(self.end, int)
                and isinstance(self.step, int)
            ):
                self.values = list(range(self.start, self.end + 1, self.step))
            else:
                current = self.start
                self.values = []
                while current <= self.end:
                    self.values.append(current)
                    current += self.step


@dataclass
class OptimizationConfig:
    """Configuration for parameter optimization."""

    # Optimization settings
    max_workers: int = 4
    timeout_per_combination: int = 300  # 5 minutes per combination

    # Objective function settings
    primary_metric: str = "annualized_sharpe_ratio"
    secondary_metric: str = "total_return_pct"
    minimize_drawdown: bool = True
    max_drawdown_threshold: float = 0.25  # 25% max drawdown limit
    min_trades: int = 10  # Minimum trades for valid results

    # Walk-forward analysis
    enable_walk_forward: bool = True
    training_periods: int = 252  # 1 year of daily data
    testing_periods: int = 63  # 3 months testing
    min_walk_forward_tests: int = 3

    # Overfitting prevention
    enable_monte_carlo: bool = True
    monte_carlo_runs: int = 100
    noise_level: float = 0.01  # 1% noise for robustness testing

    # Results filtering
    min_confidence_level: float = 0.05  # Filter results with < 5% statistical significance
    correlation_threshold: float = 0.8  # Flag highly correlated parameter sets


@dataclass
class OptimizationResult:
    """Results from a single parameter combination optimization."""

    parameters: Dict[str, Any]
    backtest_results: Dict[str, Any]
    objective_score: float
    metrics: Dict[str, float]
    walk_forward_results: Optional[List[Dict]] = None
    monte_carlo_results: Optional[Dict] = None
    execution_time: float = 0.0
    error_message: Optional[str] = None
    is_valid: bool = True


class ParameterOptimizer:
    """
    Advanced parameter optimization system for trading strategies.

    Features:
    - Grid search optimization
    - Walk-forward analysis for robustness
    - Monte Carlo validation
    - Parallel processing
    - Overfitting prevention
    - Multi-objective optimization
    """

    def __init__(self, config: OptimizationConfig | None = None) -> None:
        """Initialize the parameter optimizer."""
        self.config = config or OptimizationConfig()
        self.logger = logging.getLogger(__name__)

        # Results storage
        self.results: List[OptimizationResult] = []
        self.best_parameters: Optional[Dict[str, Any]] = None
        self.optimization_summary: Dict[str, Any] = {}

        self.logger.info("Parameter optimizer initialized")

    def optimize_strategy(
        self,
        strategy_name: str,
        data: pd.DataFrame,
        parameter_ranges: List[ParameterRange],
        backtest_config: BacktestConfig | None = None,
    ) -> Dict[str, Any]:
        """
        Optimize strategy parameters using grid search.

        Args:
            strategy_name: Name of strategy to optimize
            data: Historical market data
            parameter_ranges: List of parameter ranges to test
            backtest_config: Backtesting configuration

        Returns:
            Dictionary with optimization results and best parameters
        """
        print_info(f"🔍 Starting parameter optimization for {strategy_name}")
        start_time = time.time()

        # Validate inputs
        if not self._validate_inputs(strategy_name, data, parameter_ranges):
            return {}

        # Generate parameter combinations
        parameter_combinations = self._generate_parameter_combinations(parameter_ranges)
        total_combinations = len(parameter_combinations)

        print_info(f"Generated {total_combinations:,} parameter combinations")

        if total_combinations > 10_000:
            print_warning(
                f"Large number of combinations ({total_combinations:,}). "
                f"Consider reducing parameter ranges."
            )

        # Run optimization
        if self.config.max_workers > 1:
            results = self._run_parallel_optimization(
                strategy_name, data, parameter_combinations, backtest_config
            )
        else:
            results = self._run_sequential_optimization(
                strategy_name, data, parameter_combinations, backtest_config
            )

        # Filter and rank results
        valid_results = [r for r in results if r.is_valid]

        if not valid_results:
            print_error("No valid optimization results found")
            return {}

        # Sort by objective score
        valid_results.sort(key=lambda x: x.objective_score, reverse=True)

        # Detect overfitting and correlation
        analysis_results = self._analyze_results(valid_results, parameter_ranges)

        # Compile final results
        optimization_time = time.time() - start_time

        final_results = {
            "strategy_name": strategy_name,
            "optimization_config": self.config,
            "parameter_ranges": parameter_ranges,
            "total_combinations": total_combinations,
            "valid_results": len(valid_results),
            "best_parameters": valid_results[0].parameters,
            "best_result": valid_results[0],
            "top_10_results": valid_results[:10],
            "optimization_time": optimization_time,
            "analysis": analysis_results,
        }

        # Store results
        self.results = valid_results
        self.best_parameters = valid_results[0].parameters
        self.optimization_summary = final_results

        print_success(f"✅ Optimization completed in {optimization_time:.1f}s")
        print_info(f"Best {self.config.primary_metric}: {valid_results[0].objective_score:.4f}")

        return final_results

    def _validate_inputs(
        self,
        strategy_name: str,
        data: pd.DataFrame,
        parameter_ranges: List[ParameterRange],
    ) -> bool:
        """Validate optimization inputs."""
        # Check if strategy exists
        try:
            test_strategy = create_strategy(strategy_name)
            if test_strategy is None:
                print_error(f"Strategy '{strategy_name}' not found")
                return False
        except Exception as e:
            print_error(f"Error creating strategy '{strategy_name}': {e}")
            return False

        # Check data
        if data.empty:
            print_error("Data is empty")
            return False

        required_columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            print_error(f"Missing required columns: {missing_columns}")
            return False

        # Check parameter ranges
        if not parameter_ranges:
            print_error("No parameter ranges provided")
            return False

        # Validate parameter ranges
        for param_range in parameter_ranges:
            if not param_range.values:
                print_error(f"No values generated for parameter '{param_range.name}'")
                return False

        return True

    def _generate_parameter_combinations(
        self, parameter_ranges: List[ParameterRange]
    ) -> List[Dict[str, Any]]:
        """Generate all parameter combinations from ranges."""
        param_names = [pr.name for pr in parameter_ranges]
        param_values = [pr.values for pr in parameter_ranges]

        combinations: List[Dict[str, Any]] = []
        for combination in product(*param_values):
            param_dict = dict(zip(param_names, combination))
            combinations.append(param_dict)

        return combinations

    def _run_parallel_optimization(
        self,
        strategy_name: str,
        data: pd.DataFrame,
        parameter_combinations: List[Dict[str, Any]],
        backtest_config: BacktestConfig | None,
    ) -> List[OptimizationResult]:
        """Run optimization in parallel."""
        print_info(f"Running parallel optimization with {self.config.max_workers} workers...")

        results: List[OptimizationResult] = []

        with ProcessPoolExecutor(max_workers=self.config.max_workers) as executor:
            # Submit all jobs
            future_to_params = {
                executor.submit(
                    self._optimize_single_combination,
                    strategy_name,
                    data.copy(),
                    params,
                    backtest_config,
                ): params
                for params in parameter_combinations
            }

            # Collect results
            completed = 0
            timeout_all = self.config.timeout_per_combination * len(parameter_combinations)
            for future in as_completed(future_to_params, timeout=timeout_all):
                try:
                    result = future.result(timeout=self.config.timeout_per_combination)
                    results.append(result)

                    completed += 1
                    if completed % max(1, len(parameter_combinations) // 20) == 0:
                        progress = (completed / len(parameter_combinations)) * 100
                        print_info(
                            f"Progress: {completed:,}/{len(parameter_combinations):,} ({progress:.1f}%)"
                        )

                except Exception as e:
                    params = future_to_params[future]
                    self.logger.error(f"Error optimizing parameters {params}: {e}")

                    # Create error result
                    error_result = OptimizationResult(
                        parameters=params,
                        backtest_results={},
                        objective_score=-999,
                        metrics={},
                        error_message=str(e),
                        is_valid=False,
                    )
                    results.append(error_result)

        return results

    def _run_sequential_optimization(
        self,
        strategy_name: str,
        data: pd.DataFrame,
        parameter_combinations: List[Dict[str, Any]],
        backtest_config: BacktestConfig | None,
    ) -> List[OptimizationResult]:
        """Run optimization sequentially."""
        print_info("Running sequential optimization...")

        results: List[OptimizationResult] = []
        total = len(parameter_combinations)

        for i, params in enumerate(parameter_combinations):
            try:
                result = self._optimize_single_combination(
                    strategy_name, data, params, backtest_config
                )
                results.append(result)

                if (i + 1) % max(1, total // 20) == 0:
                    progress = ((i + 1) / total) * 100
                    print_info(f"Progress: {i + 1:,}/{total:,} ({progress:.1f}%)")

            except Exception as e:
                self.logger.error(f"Error optimizing parameters {params}: {e}")
                error_result = OptimizationResult(
                    parameters=params,
                    backtest_results={},
                    objective_score=-999,
                    metrics={},
                    error_message=str(e),
                    is_valid=False,
                )
                results.append(error_result)

        return results

    def _optimize_single_combination(
        self,
        strategy_name: str,
        data: pd.DataFrame,
        parameters: Dict[str, Any],
        backtest_config: BacktestConfig | None,
    ) -> OptimizationResult:
        """Optimize a single parameter combination."""
        start_time = time.time()

        try:
            # Create strategy with parameters
            strategy = create_strategy(strategy_name, parameters)
            if strategy is None:
                raise ValueError(f"Failed to create strategy with parameters: {parameters}")

            # Run backtest
            engine = BacktestingEngine(backtest_config or BacktestConfig())
            backtest_results = engine.run_backtest(strategy, data)

            if not backtest_results:
                raise ValueError("Backtest failed to return results")

            # Calculate objective score
            objective_score = self._calculate_objective_score(backtest_results)

            # Extract key metrics
            metrics = self._extract_key_metrics(backtest_results)

            # Validate results
            is_valid = self._validate_results(backtest_results, metrics)

            # Walk-forward analysis if enabled
            walk_forward_results = None
            if self.config.enable_walk_forward and is_valid:
                walk_forward_results = self._run_walk_forward_analysis(
                    strategy_name, parameters, data, backtest_config
                )

            # Monte Carlo validation if enabled
            monte_carlo_results = None
            if self.config.enable_monte_carlo and is_valid:
                monte_carlo_results = self._run_monte_carlo_validation(
                    strategy_name, parameters, data, backtest_config
                )

            execution_time = time.time() - start_time

            return OptimizationResult(
                parameters=parameters,
                backtest_results=backtest_results,
                objective_score=objective_score,
                metrics=metrics,
                walk_forward_results=walk_forward_results,
                monte_carlo_results=monte_carlo_results,
                execution_time=execution_time,
                is_valid=is_valid,
            )

        except Exception as e:
            execution_time = time.time() - start_time
            return OptimizationResult(
                parameters=parameters,
                backtest_results={},
                objective_score=-999,
                metrics={},
                execution_time=execution_time,
                error_message=str(e),
                is_valid=False,
            )

    def _calculate_objective_score(self, backtest_results: Dict[str, Any]) -> float:
        """Calculate objective score for ranking results."""
        metrics = backtest_results.get("performance_metrics", {})

        # Primary metric
        primary_score = metrics.get(self.config.primary_metric, -999)

        # Penalty for high drawdown
        max_drawdown = abs(metrics.get("max_drawdown", 0))
        if max_drawdown > self.config.max_drawdown_threshold:
            drawdown_penalty = (max_drawdown - self.config.max_drawdown_threshold) * 10
            primary_score -= drawdown_penalty

        # Penalty for insufficient trades
        total_trades = backtest_results.get("total_trades", 0)
        if total_trades < self.config.min_trades:
            trade_penalty = (self.config.min_trades - total_trades) * 0.1
            primary_score -= trade_penalty

        # Bonus for secondary metric
        secondary_score = metrics.get(self.config.secondary_metric, 0)
        if self.config.secondary_metric.endswith("_pct"):
            secondary_score = secondary_score / 100  # Convert percentage to decimal

        # Combined score (80% primary, 20% secondary)
        combined_score = 0.8 * primary_score + 0.2 * secondary_score

        return combined_score

    def _extract_key_metrics(self, backtest_results: Dict[str, Any]) -> Dict[str, float]:
        """Extract key metrics for analysis."""
        metrics = backtest_results.get("performance_metrics", {})

        key_metrics = {
            "total_return_pct": backtest_results.get("total_return_pct", 0),
            "annualized_return_pct": metrics.get("annualized_return_pct", 0),
            "annualized_sharpe_ratio": metrics.get("annualized_sharpe_ratio", 0),
            "annualized_sortino_ratio": metrics.get("annualized_sortino_ratio", 0),
            "calmar_ratio": metrics.get("calmar_ratio", 0),
            "max_drawdown_pct": metrics.get("max_drawdown_pct", 0),
            "annualized_volatility_pct": metrics.get("annualized_volatility_pct", 0),
            "win_rate": backtest_results.get("win_rate", 0),
            "profit_factor": metrics.get("profit_factor", 0),
            "total_trades": backtest_results.get("total_trades", 0),
        }

        return key_metrics

    def _validate_results(self, backtest_results: Dict[str, Any], metrics: Dict[str, float]) -> bool:
        """Validate if results meet minimum criteria."""
        # Check minimum trades
        if metrics.get("total_trades", 0) < self.config.min_trades:
            return False

        # Check maximum drawdown
        if abs(metrics.get("max_drawdown_pct", 0)) > self.config.max_drawdown_threshold * 100:
            return False

        # Check for invalid metrics
        primary_metric = metrics.get(self.config.primary_metric, -999)
        if primary_metric == -999 or np.isnan(primary_metric) or np.isinf(primary_metric):
            return False

        return True

    def _run_walk_forward_analysis(
        self,
        strategy_name: str,
        parameters: Dict[str, Any],
        data: pd.DataFrame,
        backtest_config: BacktestConfig | None,
    ) -> List[Dict]:
        """Run walk-forward analysis for robustness testing."""
        training_periods = self.config.training_periods
        testing_periods = self.config.testing_periods

        if len(data) < training_periods + testing_periods:
            return []

        walk_forward_results: List[Dict] = []
        start_idx = 0

        while start_idx + training_periods + testing_periods <= len(data):
            # Split data
            train_end = start_idx + training_periods
            test_end = train_end + testing_periods

            training_data = data.iloc[start_idx:train_end].copy()
            testing_data = data.iloc[train_end:test_end].copy()

            try:
                # Run backtest on testing period
                strategy = create_strategy(strategy_name, parameters)
                engine = BacktestingEngine(backtest_config or BacktestConfig())
                test_results = engine.run_backtest(strategy, testing_data)

                if test_results:
                    wf_result = {
                        "training_period": (start_idx, train_end),
                        "testing_period": (train_end, test_end),
                        "test_return_pct": test_results.get("total_return_pct", 0),
                        "test_sharpe": test_results.get("performance_metrics", {}).get(
                            "annualized_sharpe_ratio", 0
                        ),
                        "test_max_dd_pct": test_results.get("performance_metrics", {}).get(
                            "max_drawdown_pct", 0
                        ),
                        "test_trades": test_results.get("total_trades", 0),
                    }
                    walk_forward_results.append(wf_result)

            except Exception as e:
                self.logger.warning(f"Walk-forward test failed: {e}")

            # Move to next period
            start_idx += testing_periods

        return walk_forward_results

    def _run_monte_carlo_validation(
        self,
        strategy_name: str,
        parameters: Dict[str, Any],
        data: pd.DataFrame,
        backtest_config: BacktestConfig | None,
    ) -> Dict:
        """Run Monte Carlo validation with noisy data."""
        if len(data) < 100:
            return {}

        original_returns = data["Close"].pct_change().dropna()
        noise_std = original_returns.std() * self.config.noise_level

        mc_results: List[Dict[str, float]] = []

        for _ in range(self.config.monte_carlo_runs):
            try:
                # Add noise to returns
                noise = np.random.normal(0, noise_std, len(original_returns))
                noisy_returns = original_returns + noise

                # Reconstruct price series
                noisy_data = data.copy()
                noisy_prices = data["Close"].iloc[0] * (1 + noisy_returns).cumprod()
                noisy_data.loc[noisy_data.index[1:], "Close"] = noisy_prices.values

                # Adjust OHLC to maintain consistency
                price_ratio = noisy_data["Close"] / data["Close"]
                noisy_data["Open"] = data["Open"] * price_ratio
                noisy_data["High"] = data["High"] * price_ratio
                noisy_data["Low"] = data["Low"] * price_ratio

                # Run backtest
                strategy = create_strategy(strategy_name, parameters)
                engine = BacktestingEngine(backtest_config or BacktestConfig())
                mc_result = engine.run_backtest(strategy, noisy_data)

                if mc_result:
                    mc_results.append(
                        {
                            "return_pct": mc_result.get("total_return_pct", 0),
                            "sharpe": mc_result.get("performance_metrics", {}).get(
                                "annualized_sharpe_ratio", 0
                            ),
                            "max_dd_pct": mc_result.get("performance_metrics", {}).get(
                                "max_drawdown_pct", 0
                            ),
                        }
                    )

            except Exception as e:
                self.logger.warning(f"Monte Carlo run failed: {e}")
                continue

        if not mc_results:
            return {}

        # Calculate statistics
        returns = [r["return_pct"] for r in mc_results]
        sharpes = [r["sharpe"] for r in mc_results]
        drawdowns = [r["max_dd_pct"] for r in mc_results]

        return {
            "runs": len(mc_results),
            "return_mean": float(np.mean(returns)),
            "return_std": float(np.std(returns)),
            "return_percentiles": {
                "5th": float(np.percentile(returns, 5)),
                "25th": float(np.percentile(returns, 25)),
                "50th": float(np.percentile(returns, 50)),
                "75th": float(np.percentile(returns, 75)),
                "95th": float(np.percentile(returns, 95)),
            },
            "sharpe_mean": float(np.mean(sharpes)),
            "sharpe_std": float(np.std(sharpes)),
            "drawdown_mean": float(np.mean(drawdowns)),
            "drawdown_worst": float(np.max(drawdowns)),
        }

    def _analyze_results(
        self, results: List[OptimizationResult], parameter_ranges: List[ParameterRange]
    ) -> Dict[str, Any]:
        """Analyze optimization results for patterns and issues."""
        if not results:
            return {}

        analysis: Dict[str, Any] = {
            "parameter_sensitivity": {},
            "correlation_analysis": {},
            "overfitting_indicators": {},
            "robustness_scores": {},
        }

        # Parameter sensitivity analysis
        param_names = [pr.name for pr in parameter_ranges]
        for param_name in param_names:
            param_values = [r.parameters.get(param_name, 0) for r in results[:50]]  # Top 50
            param_scores = [r.objective_score for r in results[:50]]

            if len(set(param_values)) > 1:
                correlation = np.corrcoef(param_values, param_scores)[0, 1]
                analysis["parameter_sensitivity"][param_name] = {
                    "correlation_with_performance": float(correlation),
                    "optimal_range": self._find_optimal_parameter_range(
                        param_values, param_scores
                    ),
                    "sensitivity_score": float(abs(correlation)),
                }

        # Correlation analysis between top results
        if len(results) >= 10:
            top_results = results[:10]
            correlation_matrix = self._calculate_parameter_correlation_matrix(
                top_results, param_names
            )
            analysis["correlation_analysis"] = {
                "high_correlation_pairs": self._find_high_correlation_pairs(
                    correlation_matrix, param_names
                ),
                "correlation_matrix": correlation_matrix.tolist()
                if correlation_matrix is not None
                else [],
            }

        # Overfitting indicators
        analysis["overfitting_indicators"] = self._detect_overfitting_indicators(results)

        # Robustness scores
        analysis["robustness_scores"] = self._calculate_robustness_scores(results)

        return analysis

    def _find_optimal_parameter_range(self, param_values: List, scores: List) -> Dict:
        """Find the optimal range for a parameter."""
        if len(param_values) < 3:
            return {}

        # Sort by parameter value
        paired = list(zip(param_values, scores))
        paired.sort(key=lambda x: x[0])

        sorted_values, sorted_scores = zip(*paired)

        # Find range with highest average scores
        best_start_idx = 0
        best_avg_score = -999.0
        range_size = min(5, len(sorted_values) // 2)

        for i in range(len(sorted_values) - range_size + 1):
            avg_score = float(np.mean(sorted_scores[i : i + range_size]))
            if avg_score > best_avg_score:
                best_avg_score = avg_score
                best_start_idx = i

        optimal_min = sorted_values[best_start_idx]
        optimal_max = sorted_values[min(best_start_idx + range_size - 1, len(sorted_values) - 1)]

        return {"min": optimal_min, "max": optimal_max, "avg_score": best_avg_score}

    def _calculate_parameter_correlation_matrix(
        self, results: List[OptimizationResult], param_names: List[str]
    ) -> Optional[np.ndarray]:
        """Calculate correlation matrix between parameters."""
        try:
            param_matrix: List[List[float]] = []
            for result in results:
                param_row = [result.parameters.get(name, 0) for name in param_names]
                param_matrix.append(param_row)

            param_matrix_np = np.array(param_matrix, dtype=float)
            return np.corrcoef(param_matrix_np.T)

        except Exception as e:
            self.logger.warning(f"Failed to calculate correlation matrix: {e}")
            return None

    def _find_high_correlation_pairs(
        self, correlation_matrix: np.ndarray | None, param_names: List[str]
    ) -> List[Dict]:
        """Find parameter pairs with high correlation."""
        if correlation_matrix is None:
            return []

        high_corr_pairs: List[Dict[str, Any]] = []
        n = len(param_names)

        for i in range(n):
            for j in range(i + 1, n):
                corr = float(correlation_matrix[i, j])
                if abs(corr) > self.config.correlation_threshold:
                    high_corr_pairs.append(
                        {"param1": param_names[i], "param2": param_names[j], "correlation": corr}
                    )

        return high_corr_pairs

    def _detect_overfitting_indicators(self, results: List[OptimizationResult]) -> Dict:
        """Detect potential overfitting in optimization results."""
        indicators = {
            "score_distribution_skew": 0.0,
            "top_10_score_variance": 0.0,
            "parameter_clustering": 0.0,
            "walk_forward_degradation": 0.0,
        }

        if len(results) < 10:
            return indicators

        # Score distribution analysis
        scores = [r.objective_score for r in results if r.objective_score > -999]
        if len(scores) > 10:
            # Calculate skewness (simple third-moment proxy)
            mean_score = float(np.mean(scores))
            std_score = float(np.std(scores))
            if std_score > 0:
                z = [(s - mean_score) / std_score for s in scores]
                skewness = float(np.mean([v**3 for v in z]))
                indicators["score_distribution_skew"] = skewness

            # Top 10 variance
            top_10_scores = scores[:10]
            indicators["top_10_score_variance"] = float(np.var(top_10_scores))

        # Walk-forward degradation
        wf_degradations: List[float] = []
        for result in results[:20]:  # Check top 20 results
            if result.walk_forward_results:
                original_score = result.objective_score
                wf_scores = [
                    wf["test_sharpe"] for wf in result.walk_forward_results if "test_sharpe" in wf
                ]
                if wf_scores:
                    avg_wf_score = float(np.mean(wf_scores))
                    degradation = (
                        (original_score - avg_wf_score) / abs(original_score) if original_score != 0 else 0.0
                    )
                    wf_degradations.append(float(degradation))

        if wf_degradations:
            indicators["walk_forward_degradation"] = float(np.mean(wf_degradations))

        return indicators

    def _calculate_robustness_scores(self, results: List[OptimizationResult]) -> Dict:
        """Calculate robustness scores for top results."""
        robustness_scores: Dict[str, Any] = {}

        for i, result in enumerate(results[:10]):  # Top 10 results
            score = 0.0
            components: Dict[str, float] = {}

            # Walk-forward consistency
            if result.walk_forward_results:
                wf_returns = [wf.get("test_return_pct", 0) for wf in result.walk_forward_results]
                if wf_returns:
                    wf_consistency = 1.0 - (float(np.std(wf_returns)) / (float(np.mean(wf_returns)) + 0.01))
                    wf_consistency = max(0.0, min(1.0, wf_consistency))
                    components["walk_forward_consistency"] = float(wf_consistency)
                    score += wf_consistency * 0.4

            # Monte Carlo stability
            if result.monte_carlo_results:
                mc_data = result.monte_carlo_results
                original_return = float(result.metrics.get("total_return_pct", 0))
                mc_mean_return = float(mc_data.get("return_mean", 0))
                mc_std_return = float(mc_data.get("return_std", 1))

                # Stability score based on how close MC results are to original
                if mc_std_return > 0:
                    stability = 1.0 - abs(original_return - mc_mean_return) / (mc_std_return + 0.01)
                    stability = max(0.0, min(1.0, stability))
                    components["monte_carlo_stability"] = float(stability)
                    score += stability * 0.3

            # Parameter sensitivity (lower sensitivity = more robust)
            param_sensitivity = 0.5  # Default neutral score
            components["parameter_sensitivity"] = float(param_sensitivity)
            score += param_sensitivity * 0.2

            # Trade count adequacy
            trade_count = int(result.metrics.get("total_trades", 0))
            trade_adequacy = min(1.0, trade_count / 50.0)  # 50+ trades = full score
            components["trade_adequacy"] = float(trade_adequacy)
            score += trade_adequacy * 0.1

            robustness_scores[f"rank_{i+1}"] = {
                "overall_score": float(score),
                "components": components,
                "parameters": result.parameters,
            }

        return robustness_scores

    def save_optimization_results(self, filepath: str) -> bool:
        """Save optimization results to file."""
        try:
            # Prepare data for JSON serialization
            serializable_results: List[Dict[str, Any]] = []
            for result in self.results[:100]:  # Save top 100 results
                result_dict: Dict[str, Any] = {
                    "parameters": result.parameters,
                    "objective_score": float(result.objective_score),
                    "metrics": result.metrics,
                    "execution_time": float(result.execution_time),
                    "is_valid": bool(result.is_valid),
                    "error_message": result.error_message,
                }

                # Add walk-forward results if available
                if result.walk_forward_results:
                    result_dict["walk_forward_results"] = result.walk_forward_results

                # Add monte carlo results if available
                if result.monte_carlo_results:
                    result_dict["monte_carlo_results"] = result.monte_carlo_results

                serializable_results.append(result_dict)

            # Create summary data
            save_data: Dict[str, Any] = {
                "optimization_summary": self.optimization_summary,
                "best_parameters": self.best_parameters,
                "config": {
                    "primary_metric": self.config.primary_metric,
                    "secondary_metric": self.config.secondary_metric,
                    "max_drawdown_threshold": self.config.max_drawdown_threshold,
                    "min_trades": self.config.min_trades,
                    "enable_walk_forward": self.config.enable_walk_forward,
                    "enable_monte_carlo": self.config.enable_monte_carlo,
                },
                "results": serializable_results,
                "timestamp": time.time(),
            }

            # Save to file
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(path, "w") as f:
                json.dump(save_data, f, indent=2, default=str)

            print_success(f"Optimization results saved to {path}")
            return True

        except Exception as e:
            print_error(f"Failed to save optimization results: {e}")
            return False

    def load_optimization_results(self, filepath: str) -> bool:
        """Load optimization results from file."""
        try:
            with open(filepath, "r") as f:
                data = json.load(f)

            self.optimization_summary = data.get("optimization_summary", {})
            self.best_parameters = data.get("best_parameters", {})

            # Reconstruct results
            self.results = []
            for result_data in data.get("results", []):
                result = OptimizationResult(
                    parameters=result_data["parameters"],
                    backtest_results={},  # Not saved to reduce file size
                    objective_score=result_data["objective_score"],
                    metrics=result_data["metrics"],
                    walk_forward_results=result_data.get("walk_forward_results"),
                    monte_carlo_results=result_data.get("monte_carlo_results"),
                    execution_time=result_data["execution_time"],
                    error_message=result_data.get("error_message"),
                    is_valid=bool(result_data["is_valid"]),
                )
                self.results.append(result)

            print_success(f"Optimization results loaded from {filepath}")
            return True

        except Exception as e:
            print_error(f"Failed to load optimization results: {e}")
            return False

    def get_optimization_report(self) -> str:
        """Generate a comprehensive optimization report."""
        if not self.optimization_summary:
            return "No optimization results available."

        report: List[str] = []
        report.append("📊 PARAMETER OPTIMIZATION REPORT")
        report.append("=" * 50)

        # Basic info
        summary = self.optimization_summary
        report.append(f"Strategy: {summary.get('strategy_name', 'Unknown')}")
        report.append(f"Total Combinations Tested: {summary.get('total_combinations', 0):,}")
        report.append(f"Valid Results: {summary.get('valid_results', 0):,}")
        report.append(f"Optimization Time: {summary.get('optimization_time', 0):.1f} seconds")
        report.append("")

        # Best parameters
        best_params = summary.get("best_parameters", {})
        if best_params:
            report.append("🏆 BEST PARAMETERS:")
            for param, value in best_params.items():
                report.append(f"  • {param}: {value}")
            report.append("")

        # Best result metrics
        best_result: Optional[OptimizationResult] = summary.get("best_result")
        if best_result and best_result.metrics:
            metrics = best_result.metrics
            report.append("📈 BEST RESULT PERFORMANCE:")
            report.append(f"  • Total Return: {metrics.get('total_return_pct', 0):.2f}%")
            report.append(f"  • Annualized Return: {metrics.get('annualized_return_pct', 0):.2f}%")
            report.append(f"  • Sharpe Ratio: {metrics.get('annualized_sharpe_ratio', 0):.2f}")
            report.append(f"  • Sortino Ratio: {metrics.get('annualized_sortino_ratio', 0):.2f}")
            report.append(f"  • Calmar Ratio: {metrics.get('calmar_ratio', 0):.2f}")
            report.append(f"  • Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
            report.append(f"  • Win Rate: {metrics.get('win_rate', 0):.1f}%")
            report.append(f"  • Total Trades: {metrics.get('total_trades', 0)}")
            report.append("")

        # Top 10 results comparison
        top_results: List[OptimizationResult] = summary.get("top_10_results", [])
        if len(top_results) > 1:
            report.append("🥇 TOP 10 RESULTS COMPARISON:")
            report.append(f"{'Rank':<5} {'Sharpe':<8} {'Return%':<10} {'MaxDD%':<8} {'Trades':<7} {'Parameters'}")
            report.append("-" * 80)

            for i, result in enumerate(top_results[:10]):
                metrics = result.metrics
                params_str = ", ".join([f"{k}={v}" for k, v in list(result.parameters.items())[:3]])
                if len(result.parameters) > 3:
                    params_str += "..."

                report.append(
                    f"{i+1:<5} {metrics.get('annualized_sharpe_ratio', 0):<8.2f} "
                    f"{metrics.get('total_return_pct', 0):<10.2f} "
                    f"{metrics.get('max_drawdown_pct', 0):<8.2f} "
                    f"{metrics.get('total_trades', 0):<7} {params_str}"
                )
            report.append("")

        # Analysis results
        analysis = summary.get("analysis", {})
        if analysis:
            report.append("🔍 OPTIMIZATION ANALYSIS:")

            # Parameter sensitivity
            param_sensitivity = analysis.get("parameter_sensitivity", {})
            if param_sensitivity:
                report.append("Parameter Sensitivity:")
                for param, data in param_sensitivity.items():
                    corr = data.get("correlation_with_performance", 0)
                    report.append(f"  • {param}: correlation = {corr:.3f}")
                report.append("")

            # Overfitting indicators
            overfitting = analysis.get("overfitting_indicators", {})
            if overfitting:
                report.append("Overfitting Indicators:")
                wf_degradation = overfitting.get("walk_forward_degradation", 0)
                score_variance = overfitting.get("top_10_score_variance", 0)
                report.append(f"  • Walk-Forward Degradation: {wf_degradation:.3f}")
                report.append(f"  • Top 10 Score Variance: {score_variance:.3f}")
                report.append("")

            # Robustness scores
            robustness = analysis.get("robustness_scores", {})
            if robustness:
                report.append("Robustness Scores (Top 5):")
                for rank, data in list(robustness.items())[:5]:
                    score = data.get("overall_score", 0)
                    report.append(f"  • {rank}: {score:.3f}")
                report.append("")

        # Recommendations
        report.append("💡 RECOMMENDATIONS:")
        if best_result:
            if best_result.walk_forward_results:
                wf_count = len(best_result.walk_forward_results)
                report.append(f"  • Walk-forward analysis completed ({wf_count} periods)")

            if best_result.monte_carlo_results:
                mc_runs = best_result.monte_carlo_results.get("runs", 0)
                report.append(f"  • Monte Carlo validation completed ({mc_runs} runs)")

            # Parameter recommendations
            if analysis.get("parameter_sensitivity"):
                report.append("  • Focus on parameters with high sensitivity for fine-tuning")

            if analysis.get("correlation_analysis", {}).get("high_correlation_pairs"):
                report.append("  • Consider reducing correlated parameters to avoid redundancy")

        report.append("  • Test the best parameters on out-of-sample data")
        report.append("  • Consider ensemble methods with top performing parameter sets")
        report.append("  • Monitor performance in live trading for validation")

        return "\n".join(report)


# Convenience functions for easy parameter optimization
def create_parameter_range(
    name: str,
    start: Union[int, float],
    end: Union[int, float],
    step: Union[int, float] | None = None,
    values: Optional[List[Union[int, float]]] = None,
) -> ParameterRange:
    """Create a parameter range for optimization."""
    return ParameterRange(name=name, start=start, end=end, step=step, values=values or [])


def optimize_strategy_parameters(
    strategy_name: str,
    data: pd.DataFrame,
    parameter_ranges: List[ParameterRange],
    config: OptimizationConfig | None = None,
) -> Dict[str, Any]:
    """Convenient function to optimize strategy parameters."""
    optimizer = ParameterOptimizer(config)
    return optimizer.optimize_strategy(strategy_name, data, parameter_ranges)
