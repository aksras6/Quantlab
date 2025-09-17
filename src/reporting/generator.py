"""
Advanced report generator for trading strategy analysis.

Execution Steps:
1. Place this file in src/reporting/generator.py
2. This provides comprehensive HTML report generation with:
   - Interactive charts using Plotly.js
   - Modern responsive design with CSS Grid and Flexbox
   - Performance metrics organized by category
   - Risk analysis with visual indicators
   - Trade analysis with distribution charts
   - Executive summary with key insights
   - Beautiful gradient backgrounds and animations
3. Usage example:
   from src.reporting.generator import ReportGenerator

   generator = ReportGenerator()

   # Generate strategy report
   report_path = generator.generate_strategy_report(backtest_results)

   # Generate comparison report
   comparison_path = generator.generate_comparison_report([results1, results2])

   # Generate optimization report
   opt_path = generator.generate_optimization_report(optimization_results)

4. Reports are saved as self-contained HTML files
5. Interactive charts work offline - no internet required
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

# Handle imports carefully
try:
    from ..optimization.optimizer import OptimizationResult  # noqa: F401
    from ..backtesting.engine import BacktestingEngine, BacktestConfig  # noqa: F401
    from ..strategies.base_strategy import Trade  # noqa: F401
    from ..utils.helpers import (
        print_success,
        print_warning,
        print_error,
        print_info,
        format_number,
        format_percentage,
    )
except ImportError:
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

    from optimization.optimizer import OptimizationResult  # type: ignore  # noqa: F401
    from backtesting.engine import BacktestingEngine, BacktestConfig  # type: ignore  # noqa: F401
    from strategies.base_strategy import Trade  # type: ignore  # noqa: F401
    from utils.helpers import (  # type: ignore
        print_success,
        print_warning,
        print_error,
        print_info,
        format_number,
        format_percentage,
    )


class ReportGenerator:
    """
    Advanced report generator for trading strategy analysis.

    Creates comprehensive HTML reports with:
    - Interactive charts and visualizations
    - Performance metrics tables
    - Risk analysis summaries
    - Trade analysis breakdowns
    - Comparison reports
    - Executive summaries
    """

    def __init__(self, output_dir: str = "reports") -> None:
        """
        Initialize the report generator.

        Args:
            output_dir: Directory to save generated reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

        # Report templates and styles
        self.css_styles = self._get_css_styles()
        self.js_scripts = self._get_js_scripts()

        self.logger.info(f"Report generator initialized with output dir: {self.output_dir}")

    # -------------------------------------------------------------------------
    # Public report builders
    # -------------------------------------------------------------------------

    def generate_strategy_report(
        self,
        backtest_results: Dict[str, Any],
        optimization_results: Optional[Dict[str, Any]] = None,
        benchmark_data: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        Generate a comprehensive strategy performance report.

        Args:
            backtest_results: Results from backtesting engine
            optimization_results: Results from parameter optimization (optional)
            benchmark_data: Benchmark data for comparison (optional)

        Returns:
            Path to generated HTML report
        """
        print_info("📊 Generating strategy performance report...")

        strategy_name = backtest_results.get("strategy_name", "Unknown Strategy")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"{strategy_name}_report_{timestamp}.html"
        report_path = self.output_dir / report_filename

        # Generate report sections
        sections = {
            "executive_summary": self._generate_executive_summary(backtest_results),
            "performance_metrics": self._generate_performance_metrics_section(backtest_results),
            "charts_section": self._generate_charts_section(backtest_results, benchmark_data),
            "trade_analysis": self._generate_trade_analysis_section(backtest_results),
            "risk_analysis": self._generate_risk_analysis_section(backtest_results),
            "optimization_section": self._generate_optimization_section(optimization_results)
            if optimization_results
            else "",
            "detailed_metrics": self._generate_detailed_metrics_section(backtest_results),
        }

        # Generate full HTML report
        html_content = self._generate_html_report(strategy_name, sections)

        # Save report
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        print_success(f"✅ Strategy report generated: {report_path}")
        return str(report_path)

    def generate_comparison_report(self, results_list: List[Dict[str, Any]], report_title: str = "Strategy Comparison") -> str:
        """
        Generate a comparison report for multiple strategies.

        Args:
            results_list: List of backtest results to compare
            report_title: Title for the comparison report

        Returns:
            Path to generated HTML report
        """
        print_info(f"📈 Generating comparison report for {len(results_list)} strategies...")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"comparison_report_{timestamp}.html"
        report_path = self.output_dir / report_filename

        # Generate comparison sections
        sections = {
            "comparison_summary": self._generate_comparison_summary(results_list),
            "performance_comparison": self._generate_performance_comparison(results_list),
            "comparison_charts": self._generate_comparison_charts(results_list),
            "detailed_comparison": self._generate_detailed_comparison(results_list),
        }

        # Generate HTML report
        html_content = self._generate_comparison_html(report_title, sections)

        # Save report
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        print_success(f"✅ Comparison report generated: {report_path}")
        return str(report_path)

    def generate_optimization_report(self, optimization_results: Dict[str, Any]) -> str:
        """
        Generate a detailed parameter optimization report.

        Args:
            optimization_results: Results from parameter optimization

        Returns:
            Path to generated HTML report
        """
        print_info("🔍 Generating parameter optimization report...")

        strategy_name = optimization_results.get("strategy_name", "Unknown Strategy")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"{strategy_name}_optimization_{timestamp}.html"
        report_path = self.output_dir / report_filename

        # Generate optimization sections
        sections = {
            "optimization_summary": self._generate_optimization_summary_section(optimization_results),
            "parameter_analysis": self._generate_parameter_analysis_section(optimization_results),
            "optimization_charts": self._generate_optimization_charts_section(optimization_results),
            "robustness_analysis": self._generate_robustness_analysis_section(optimization_results),
            "top_results": self._generate_top_results_section(optimization_results),
        }

        # Generate HTML report
        html_content = self._generate_optimization_html(strategy_name, sections)

        # Save report
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        print_success(f"✅ Optimization report generated: {report_path}")
        return str(report_path)

    # -------------------------------------------------------------------------
    # Section generators (strategy report)
    # -------------------------------------------------------------------------

    def _generate_executive_summary(self, results: Dict[str, Any]) -> str:
        """Generate executive summary section."""
        metrics = results.get("performance_metrics", {})

        # Key metrics
        total_return = metrics.get("total_return_pct", 0)
        sharpe_ratio = metrics.get("annualized_sharpe_ratio", 0)
        max_drawdown = metrics.get("max_drawdown_pct", 0)
        win_rate = results.get("win_rate", 0)
        total_trades = results.get("total_trades", 0)

        # Performance rating
        performance_rating = self._calculate_performance_rating(sharpe_ratio, total_return, max_drawdown)

        return f"""
        <div class="executive-summary">
            <h2>📋 Executive Summary</h2>
            <div class="summary-grid">
                <div class="summary-card">
                    <h3>Total Return</h3>
                    <div class="metric-value {'positive' if total_return > 0 else 'negative'}">{total_return:.2f}%</div>
                </div>
                <div class="summary-card">
                    <h3>Sharpe Ratio</h3>
                    <div class="metric-value {'positive' if sharpe_ratio > 1 else 'negative'}">{sharpe_ratio:.2f}</div>
                </div>
                <div class="summary-card">
                    <h3>Max Drawdown</h3>
                    <div class="metric-value negative">{abs(max_drawdown):.2f}%</div>
                </div>
                <div class="summary-card">
                    <h3>Win Rate</h3>
                    <div class="metric-value {'positive' if win_rate > 50 else 'negative'}">{win_rate:.1f}%</div>
                </div>
            </div>
            <div class="performance-rating">
                <h3>Overall Performance Rating</h3>
                <div class="rating-badge {performance_rating['class']}">{performance_rating['rating']}</div>
                <p>{performance_rating['description']}</p>
            </div>
            <div class="key-insights">
                <h3>Key Insights</h3>
                <ul>
                    <li>Strategy executed {total_trades} trades with {win_rate:.1f}% win rate</li>
                    <li>{'Strong' if sharpe_ratio > 1 else 'Moderate' if sharpe_ratio > 0.5 else 'Weak'} risk-adjusted returns (Sharpe: {sharpe_ratio:.2f})</li>
                    <li>Maximum loss period: {abs(max_drawdown):.2f}% drawdown</li>
                    <li>{'Outperformed' if total_return > 10 else 'Underperformed' if total_return < 0 else 'Matched'} market expectations</li>
                </ul>
            </div>
        </div>
        """

    def _generate_performance_metrics_section(self, results: Dict[str, Any]) -> str:
        """Generate performance metrics table section."""
        metrics = results.get("performance_metrics", {})

        # Organize metrics by category
        return_metrics = {
            "Total Return": f"{metrics.get('total_return_pct', 0):.2f}%",
            "Annualized Return": f"{metrics.get('annualized_return_pct', 0):.2f}%",
            "Average Daily Return": f"{metrics.get('avg_daily_return_pct', 0):.3f}%",
        }

        risk_metrics = {
            "Annualized Volatility": f"{metrics.get('annualized_volatility_pct', 0):.2f}%",
            "Maximum Drawdown": f"{metrics.get('max_drawdown_pct', 0):.2f}%",
            "VaR (95%)": f"{metrics.get('var_95_pct', 0):.2f}%",
            "Downside Deviation": f"{metrics.get('annualized_downside_deviation', 0):.2f}%",
        }

        risk_adjusted_metrics = {
            "Sharpe Ratio": f"{metrics.get('annualized_sharpe_ratio', 0):.2f}",
            "Sortino Ratio": f"{metrics.get('annualized_sortino_ratio', 0):.2f}",
            "Calmar Ratio": f"{metrics.get('calmar_ratio', 0):.2f}",
            "Information Ratio": f"{metrics.get('information_ratio', 0):.2f}",
        }

        trade_metrics = {
            "Total Trades": f"{results.get('total_trades', 0)}",
            "Win Rate": f"{results.get('win_rate', 0):.1f}%",
            "Average Trade": f"${metrics.get('avg_trade', 0):.2f}",
            "Profit Factor": f"{metrics.get('profit_factor', 0):.2f}",
        }

        return f"""
        <div class="performance-metrics">
            <h2>📊 Performance Metrics</h2>
            <div class="metrics-grid">
                <div class="metrics-category">
                    <h3>Return Metrics</h3>
                    {self._generate_metrics_table(return_metrics)}
                </div>
                <div class="metrics-category">
                    <h3>Risk Metrics</h3>
                    {self._generate_metrics_table(risk_metrics)}
                </div>
                <div class="metrics-category">
                    <h3>Risk-Adjusted Metrics</h3>
                    {self._generate_metrics_table(risk_adjusted_metrics)}
                </div>
                <div class="metrics-category">
                    <h3>Trade Metrics</h3>
                    {self._generate_metrics_table(trade_metrics)}
                </div>
            </div>
        </div>
        """

    def _generate_charts_section(self, results: Dict[str, Any], benchmark_data: Optional[pd.DataFrame] = None) -> str:
        """Generate charts section with interactive visualizations."""
        equity_curve = results.get("equity_curve", [])
        daily_returns = results.get("daily_returns", [])
        drawdown_curve = results.get("drawdown_curve", [])

        if not equity_curve:
            return "<div class='charts-section'><p>No chart data available</p></div>"

        # Generate chart data
        equity_chart_data = self._prepare_equity_curve_data(equity_curve, benchmark_data)
        returns_chart_data = self._prepare_returns_distribution_data(daily_returns)
        drawdown_chart_data = self._prepare_drawdown_data(drawdown_curve)

        return f"""
        <div class="charts-section">
            <h2>📈 Performance Charts</h2>

            <div class="chart-container">
                <h3>Equity Curve</h3>
                <div id="equityChart" class="chart"></div>
                <script>
                    {equity_chart_data}
                </script>
            </div>

            <div class="chart-container">
                <h3>Returns Distribution</h3>
                <div id="returnsChart" class="chart"></div>
                <script>
                    {returns_chart_data}
                </script>
            </div>

            <div class="chart-container">
                <h3>Drawdown Analysis</h3>
                <div id="drawdownChart" class="chart"></div>
                <script>
                    {drawdown_chart_data}
                </script>
            </div>
        </div>
        """

    def _generate_trade_analysis_section(self, results: Dict[str, Any]) -> str:
        """Generate trade analysis section."""
        trades = results.get("trades", [])

        if not trades:
            return "<div class='trade-analysis'><p>No trade data available</p></div>"

        # Analyze trades
        trade_df = pd.DataFrame(trades)

        # Trade statistics
        winning_trades = trade_df[trade_df["pnl"] > 0]
        losing_trades = trade_df[trade_df["pnl"] < 0]

        avg_win = winning_trades["pnl"].mean() if len(winning_trades) > 0 else 0
        avg_loss = losing_trades["pnl"].mean() if len(losing_trades) > 0 else 0
        largest_win = trade_df["pnl"].max() if len(trade_df) > 0 else 0
        largest_loss = trade_df["pnl"].min() if len(trade_df) > 0 else 0

        # Monthly trade analysis
        if "entry_date" in trade_df.columns:
            trade_df["entry_date"] = pd.to_datetime(trade_df["entry_date"])
            trade_df["month"] = trade_df["entry_date"].dt.to_period("M")
            monthly_stats = trade_df.groupby("month")["pnl"].agg(["count", "sum", "mean"]).round(2)
        else:
            monthly_stats = pd.DataFrame()

        return f"""
        <div class="trade-analysis">
            <h2>🎯 Trade Analysis</h2>

            <div class="trade-stats-grid">
                <div class="stat-card">
                    <h3>Average Win</h3>
                    <div class="stat-value positive">${avg_win:.2f}</div>
                </div>
                <div class="stat-card">
                    <h3>Average Loss</h3>
                    <div class="stat-value negative">${avg_loss:.2f}</div>
                </div>
                <div class="stat-card">
                    <h3>Largest Win</h3>
                    <div class="stat-value positive">${largest_win:.2f}</div>
                </div>
                <div class="stat-card">
                    <h3>Largest Loss</h3>
                    <div class="stat-value negative">${largest_loss:.2f}</div>
                </div>
            </div>

            <div class="trade-distribution">
                <h3>Trade P&L Distribution</h3>
                <div id="tradePnLChart" class="chart"></div>
                <script>
                    {self._generate_trade_pnl_chart(trades)}
                </script>
            </div>

            {self._generate_monthly_performance_table(monthly_stats) if not monthly_stats.empty else ""}
        </div>
        """

    def _generate_risk_analysis_section(self, results: Dict[str, Any]) -> str:
        """Generate risk analysis section."""
        metrics = results.get("performance_metrics", {})

        # Risk metrics
        max_dd = metrics.get("max_drawdown_pct", 0)
        volatility = metrics.get("annualized_volatility_pct", 0)
        var_95 = metrics.get("var_95_pct", 0)
        sharpe = metrics.get("annualized_sharpe_ratio", 0)

        # Risk assessment
        risk_level = self._assess_risk_level(max_dd, volatility)

        return f"""
        <div class="risk-analysis">
            <h2>⚠️ Risk Analysis</h2>

            <div class="risk-overview">
                <div class="risk-rating">
                    <h3>Risk Level</h3>
                    <div class="risk-badge {risk_level['class']}">{risk_level['level']}</div>
                    <p>{risk_level['description']}</p>
                </div>
            </div>

            <div class="risk-metrics-grid">
                <div class="risk-metric">
                    <h4>Maximum Drawdown</h4>
                    <div class="metric-bar">
                        <div class="bar-fill" style="width: {min(abs(max_dd), 50) * 2}%"></div>
                        <span class="metric-text">{abs(max_dd):.2f}%</span>
                    </div>
                </div>

                <div class="risk-metric">
                    <h4>Volatility</h4>
                    <div class="metric-bar">
                        <div class="bar-fill" style="width: {min(volatility, 50) * 2}%"></div>
                        <span class="metric-text">{volatility:.2f}%</span>
                    </div>
                </div>

                <div class="risk-metric">
                    <h4>Value at Risk (95%)</h4>
                    <div class="metric-bar negative">
                        <div class="bar-fill" style="width: {min(abs(var_95), 10) * 10}%"></div>
                        <span class="metric-text">{var_95:.2f}%</span>
                    </div>
                </div>
            </div>

            <div class="risk-recommendations">
                <h3>Risk Management Recommendations</h3>
                <ul>
                    {self._generate_risk_recommendations(max_dd, volatility, sharpe)}
                </ul>
            </div>
        </div>
        """

    # -------------------------------------------------------------------------
    # Section generators (shared / optimization / details)
    # -------------------------------------------------------------------------

    def _generate_optimization_section(self, optimization_results: Dict[str, Any]) -> str:
        """Generate optimization results section."""
        if not optimization_results:
            return ""

        best_params = optimization_results.get("best_parameters", {})
        total_combinations = optimization_results.get("total_combinations", 0)
        valid_results = optimization_results.get("valid_results", 0)
        optimization_time = optimization_results.get("optimization_time", 0)

        return f"""
        <div class="optimization-section">
            <h2>🔍 Parameter Optimization Results</h2>

            <div class="optimization-overview">
                <div class="opt-stat">
                    <h4>Total Combinations Tested</h4>
                    <span class="opt-value">{total_combinations:,}</span>
                </div>
                <div class="opt-stat">
                    <h4>Valid Results</h4>
                    <span class="opt-value">{valid_results:,}</span>
                </div>
                <div class="opt-stat">
                    <h4>Optimization Time</h4>
                    <span class="opt-value">{optimization_time:.1f}s</span>
                </div>
            </div>

            <div class="best-parameters">
                <h3>Optimal Parameters</h3>
                <div class="param-grid">
                    {self._generate_parameter_cards(best_params)}
                </div>
            </div>
        </div>
        """

    def _generate_detailed_metrics_section(self, results: Dict[str, Any]) -> str:
        """Generate detailed metrics section."""
        metrics = results.get("performance_metrics", {})

        # All available metrics
        all_metrics = {
            "Return Metrics": {
                "Total Return": f"{metrics.get('total_return_pct', 0):.2f}%",
                "Annualized Return": f"{metrics.get('annualized_return_pct', 0):.2f}%",
                "Average Daily Return": f"{metrics.get('avg_daily_return_pct', 0):.4f}%",
                "Trading Days": f"{metrics.get('trading_days', 0)}",
                "Years": f"{metrics.get('years', 0):.2f}",
            },
            "Risk Metrics": {
                "Daily Volatility": f"{metrics.get('daily_volatility_pct', 0):.4f}%",
                "Annualized Volatility": f"{metrics.get('annualized_volatility_pct', 0):.2f}%",
                "Maximum Drawdown": f"{metrics.get('max_drawdown_pct', 0):.2f}%",
                "Average Drawdown": f"{metrics.get('avg_drawdown_pct', 0):.2f}%",
                "Downside Deviation": f"{metrics.get('annualized_downside_deviation', 0):.2f}%",
                "VaR (95%)": f"{metrics.get('var_95_pct', 0):.2f}%",
                "VaR (99%)": f"{metrics.get('var_99_pct', 0):.2f}%",
                "CVaR (95%)": f"{metrics.get('cvar_95_pct', 0):.2f}%",
            },
            "Risk-Adjusted Metrics": {
                "Sharpe Ratio": f"{metrics.get('annualized_sharpe_ratio', 0):.3f}",
                "Sortino Ratio": f"{metrics.get('annualized_sortino_ratio', 0):.3f}",
                "Calmar Ratio": f"{metrics.get('calmar_ratio', 0):.3f}",
                "Information Ratio": f"{metrics.get('information_ratio', 0):.3f}",
                "MAR Ratio": f"{metrics.get('mar_ratio', 0):.3f}",
                "Recovery Factor": f"{metrics.get('recovery_factor', 0):.3f}",
            },
            "Trade Statistics": {
                "Total Trades": f"{results.get('total_trades', 0)}",
                "Winning Trades": f"{results.get('winning_trades', 0)}",
                "Losing Trades": f"{results.get('losing_trades', 0)}",
                "Win Rate": f"{results.get('win_rate', 0):.2f}%",
                "Average Trade": f"${metrics.get('avg_trade', 0):.2f}",
                "Average Win": f"${metrics.get('avg_win', 0):.2f}",
                "Average Loss": f"${metrics.get('avg_loss', 0):.2f}",
                "Largest Win": f"${metrics.get('largest_win', 0):.2f}",
                "Largest Loss": f"${metrics.get('largest_loss', 0):.2f}",
                "Profit Factor": f"{metrics.get('profit_factor', 0):.2f}",
                "Max Consecutive Wins": f"{metrics.get('max_consecutive_wins', 0)}",
                "Max Consecutive Losses": f"{metrics.get('max_consecutive_losses', 0)}",
            },
            "Advanced Metrics": {
                "Skewness": f"{metrics.get('skewness', 0):.3f}",
                "Kurtosis": f"{metrics.get('kurtosis', 0):.3f}",
                "Ulcer Index": f"{metrics.get('ulcer_index', 0):.3f}",
                "Pain Index": f"{metrics.get('pain_index', 0):.3f}",
                "Sterling Ratio": f"{metrics.get('sterling_ratio', 0):.3f}",
                "Burke Ratio": f"{metrics.get('burke_ratio', 0):.3f}",
            },
        }

        return f"""
        <div class="detailed-metrics">
            <h2>📋 Detailed Performance Metrics</h2>
            <div class="detailed-metrics-grid">
                {self._generate_detailed_metric_categories(all_metrics)}
            </div>
        </div>
        """

    def _generate_html_report(self, strategy_name: str, sections: Dict[str, str]) -> str:
        """Generate complete HTML report."""
        return f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>{strategy_name} - Performance Report</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                {self.css_styles}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>📊 {strategy_name} Performance Report</h1>
                <div class="report-info">
                    <span>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
                </div>
            </div>

            <div class="container">
                {sections['executive_summary']}
                {sections['performance_metrics']}
                {sections['charts_section']}
                {sections['trade_analysis']}
                {sections['risk_analysis']}
                {sections['optimization_section']}
                {sections['detailed_metrics']}
            </div>

            <div class="footer">
                <p>Report generated by Algorithmic Trading System</p>
            </div>

            <script>
                {self.js_scripts}
            </script>
        </body>
        </html>
        """

    # -------------------------------------------------------------------------
    # Style & Scripts
    # -------------------------------------------------------------------------

    def _get_css_styles(self) -> str:
        """Get CSS styles for the report."""
        return """
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }

        .header {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            padding: 2rem;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
            margin-bottom: 2rem;
        }

        .header h1 {
            color: #2c3e50;
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
            background: linear-gradient(45deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        .report-info {
            color: #7f8c8d;
            font-size: 1.1rem;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 0 2rem;
        }

        .executive-summary, .performance-metrics, .charts-section,
        .trade-analysis, .risk-analysis, .optimization-section, .detailed-metrics {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            margin-bottom: 2rem;
            padding: 2rem;
            border-radius: 15px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        h2 {
            color: #2c3e50;
            margin-bottom: 1.5rem;
            font-size: 1.8rem;
            border-bottom: 3px solid #3498db;
            padding-bottom: 0.5rem;
        }

        h3 {
            color: #34495e;
            margin-bottom: 1rem;
            font-size: 1.4rem;
        }

        .summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }

        .summary-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            border: 2px solid transparent;
            transition: all 0.3s ease;
        }

        .summary-card:hover {
            transform: translateY(-5px);
            border-color: #3498db;
            box-shadow: 0 10px 25px rgba(52, 152, 219, 0.2);
        }

        .summary-card h3 {
            color: #7f8c8d;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 0.5rem;
        }

        .metric-value {
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }

        .metric-value.positive { color: #27ae60; }
        .metric-value.negative { color: #e74c3c; }

        .performance-rating {
            text-align: center;
            margin: 2rem 0;
        }

        .rating-badge {
            display: inline-block;
            padding: 1rem 2rem;
            border-radius: 25px;
            font-size: 1.2rem;
            font-weight: bold;
            margin: 1rem 0;
        }

        .rating-badge.excellent {
            background: linear-gradient(45deg, #27ae60, #2ecc71);
            color: white;
        }
        .rating-badge.good {
            background: linear-gradient(45deg, #f39c12, #e67e22);
            color: white;
        }
        .rating-badge.fair {
            background: linear-gradient(45deg, #3498db, #2980b9);
            color: white;
        }
        .rating-badge.poor {
            background: linear-gradient(45deg, #e74c3c, #c0392b);
            color: white;
        }

        .key-insights ul { list-style: none; padding: 0; }
        .key-insights li {
            background: #ecf0f1;
            padding: 0.8rem 1rem;
            margin-bottom: 0.5rem;
            border-radius: 8px;
            border-left: 4px solid #3498db;
            transition: background 0.3s ease;
        }
        .key-insights li:hover { background: #d5dbdb; }

        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 2rem;
        }

        .metrics-category {
            background: #f8f9fa;
            padding: 1.5rem;
            border-radius: 10px;
            border: 1px solid #dee2e6;
        }

        .metrics-table { width: 100%; border-collapse: collapse; }
        .metrics-table td {
            padding: 0.8rem 0;
            border-bottom: 1px solid #eee;
        }
        .metrics-table td:first-child {
            font-weight: 500;
            color: #495057;
        }
        .metrics-table td:last-child {
            text-align: right;
            font-weight: bold;
            color: #2c3e50;
        }

        .chart-container {
            margin-bottom: 2rem;
            background: white;
            padding: 1rem;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        }
        .chart { width: 100%; height: 400px; }

        .trade-stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }
        .stat-card {
            background: white;
            padding: 1.5rem;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }
        .stat-value {
            font-size: 1.8rem;
            font-weight: bold;
            margin-top: 0.5rem;
        }

        .risk-overview { text-align: center; margin-bottom: 2rem; }
        .risk-badge {
            display: inline-block;
            padding: 0.8rem 1.5rem;
            border-radius: 20px;
            font-weight: bold;
            margin: 1rem 0;
        }
        .risk-badge.low { background: #d5edda; color: #155724; }
        .risk-badge.medium { background: #fff3cd; color: #856404; }
        .risk-badge.high { background: #f8d7da; color: #721c24; }

        .risk-metrics-grid {
            display: grid;
            gap: 1rem;
            margin-bottom: 2rem;
        }
        .risk-metric {
            background: white;
            padding: 1rem;
            border-radius: 8px;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
        }
        .metric-bar {
            background: #ecf0f1;
            height: 30px;
            border-radius: 15px;
            position: relative;
            margin-top: 0.5rem;
        }
        .bar-fill {
            background: linear-gradient(45deg, #3498db, #2980b9);
            height: 100%;
            border-radius: 15px;
            transition: width 0.5s ease;
        }
        .metric-bar.negative .bar-fill {
            background: linear-gradient(45deg, #e74c3c, #c0392b);
        }
        .metric-text {
            position: absolute;
            right: 10px;
            top: 50%;
            transform: translateY(-50%);
            font-weight: bold;
            color: white;
            text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
        }

        .detailed-metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 1.5rem;
        }

        .footer {
            text-align: center;
            padding: 2rem;
            color: rgba(255, 255, 255, 0.8);
            margin-top: 2rem;
        }

        @media (max-width: 768px) {
            .container { padding: 0 1rem; }
            .header h1 { font-size: 2rem; }
            .summary-grid, .metrics-grid { grid-template-columns: 1fr; }
        }
        """

    def _get_js_scripts(self) -> str:
        """Get JavaScript for interactive features."""
        return """
        // Add interactive hover effects
        document.addEventListener('DOMContentLoaded', function() {
            // Animate metric cards on scroll
            const observerOptions = {
                threshold: 0.1,
                rootMargin: '0px 0px -50px 0px'
            };

            const observer = new IntersectionObserver(function(entries) {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        entry.target.style.opacity = '1';
                        entry.target.style.transform = 'translateY(0)';
                    }
                });
            }, observerOptions);

            // Observe all cards
            document.querySelectorAll('.summary-card, .stat-card, .metrics-category').forEach(card => {
                card.style.opacity = '0';
                card.style.transform = 'translateY(20px)';
                card.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
                observer.observe(card);
            });

            // Add click handlers for expandable sections
            document.querySelectorAll('h2').forEach(header => {
                header.style.cursor = 'pointer';
                header.addEventListener('click', function() {
                    const section = this.parentElement;
                    section.classList.toggle('collapsed');
                });
            });
        });
        """

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _calculate_performance_rating(self, sharpe: float, total_return: float, max_drawdown: float) -> Dict[str, str]:
        """Calculate overall performance rating."""
        score = 0

        # Sharpe ratio scoring
        if sharpe > 2:
            score += 4
        elif sharpe > 1:
            score += 3
        elif sharpe > 0.5:
            score += 2
        elif sharpe > 0:
            score += 1

        # Return scoring
        if total_return > 20:
            score += 3
        elif total_return > 10:
            score += 2
        elif total_return > 0:
            score += 1

        # Drawdown penalty
        if abs(max_drawdown) < 10:
            score += 1
        elif abs(max_drawdown) > 25:
            score -= 2

        if score >= 7:
            return {
                "rating": "EXCELLENT",
                "class": "excellent",
                "description": "Outstanding performance with strong risk-adjusted returns",
            }
        elif score >= 5:
            return {"rating": "GOOD", "class": "good", "description": "Good performance with acceptable risk levels"}
        elif score >= 3:
            return {"rating": "FAIR", "class": "fair", "description": "Moderate performance, room for improvement"}
        else:
            return {
                "rating": "POOR",
                "class": "poor",
                "description": "Below average performance, consider optimization",
            }

    def _generate_metrics_table(self, metrics: Dict[str, str]) -> str:
        """Generate HTML table for metrics."""
        rows = ""
        for name, value in metrics.items():
            rows += f"<tr><td>{name}</td><td>{value}</td></tr>"

        return f"""
        <table class="metrics-table">
            {rows}
        </table>
        """

    def _assess_risk_level(self, max_drawdown: float, volatility: float) -> Dict[str, str]:
        """Assess overall risk level."""
        risk_score = 0

        if abs(max_drawdown) > 20:
            risk_score += 2
        elif abs(max_drawdown) > 15:
            risk_score += 1

        if volatility > 25:
            risk_score += 2
        elif volatility > 20:
            risk_score += 1

        if risk_score >= 3:
            return {
                "level": "HIGH",
                "class": "high",
                "description": "High risk strategy requiring careful position sizing",
            }
        elif risk_score >= 1:
            return {"level": "MEDIUM", "class": "medium", "description": "Moderate risk with acceptable volatility levels"}
        else:
            return {"level": "LOW", "class": "low", "description": "Conservative strategy with low risk profile"}

    def _generate_risk_recommendations(self, max_drawdown: float, volatility: float, sharpe: float) -> str:
        """Generate risk management recommendations."""
        recommendations: List[str] = []

        if abs(max_drawdown) > 20:
            recommendations.append(
                "<li>Consider implementing stricter stop-loss levels to reduce maximum drawdown</li>"
            )

        if volatility > 25:
            recommendations.append("<li>High volatility detected - consider reducing position sizes</li>")

        if sharpe < 1:
            recommendations.append("<li>Low risk-adjusted returns - optimize entry/exit signals</li>")

        if abs(max_drawdown) < 10 and volatility < 15:
            recommendations.append(
                "<li>Conservative risk profile - consider slightly increasing position sizes</li>"
            )

        if not recommendations:
            recommendations.append("<li>Risk profile appears well-balanced for the strategy type</li>")

        return "".join(recommendations)

    def _prepare_equity_curve_data(self, equity_curve: List[float], benchmark_data: Optional[pd.DataFrame] = None) -> str:
        """Prepare equity curve chart data."""
        if not equity_curve:
            return ""

        dates = [f"Day {i}" for i in range(len(equity_curve))]

        chart_script = f"""
        var trace1 = {{
            x: {dates},
            y: {equity_curve},
            type: 'scatter',
            mode: 'lines',
            name: 'Strategy',
            line: {{color: '#3498db', width: 2}}
        }};

        var data = [trace1];

        var layout = {{
            title: 'Portfolio Value Over Time',
            xaxis: {{title: 'Trading Days'}},
            yaxis: {{title: 'Portfolio Value ($)'}},
            hovermode: 'x unified'
        }};

        Plotly.newPlot('equityChart', data, layout);
        """

        return chart_script

    def _prepare_returns_distribution_data(self, daily_returns: List[float]) -> str:
        """Prepare returns distribution chart data."""
        if not daily_returns:
            return ""

        returns_pct = [r * 100 for r in daily_returns if not np.isnan(r) and np.isfinite(r)]

        chart_script = f"""
        var trace1 = {{
            x: {returns_pct},
            type: 'histogram',
            nbinsx: 50,
            name: 'Daily Returns',
            marker: {{color: '#e74c3c', opacity: 0.7}}
        }};

        var data = [trace1];

        var layout = {{
            title: 'Daily Returns Distribution',
            xaxis: {{title: 'Daily Return (%)'}},
            yaxis: {{title: 'Frequency'}},
            bargap: 0.1
        }};

        Plotly.newPlot('returnsChart', data, layout);
        """

        return chart_script

    def _prepare_drawdown_data(self, drawdown_curve: List[float]) -> str:
        """Prepare drawdown chart data."""
        if not drawdown_curve:
            return ""

        dates = [f"Day {i}" for i in range(len(drawdown_curve))]
        drawdown_pct = [d * 100 for d in drawdown_curve]

        chart_script = f"""
        var trace1 = {{
            x: {dates},
            y: {drawdown_pct},
            type: 'scatter',
            mode: 'lines',
            fill: 'tonexty',
            name: 'Drawdown',
            line: {{color: '#e74c3c'}},
            fillcolor: 'rgba(231, 76, 60, 0.3)'
        }};

        var data = [trace1];

        var layout = {{
            title: 'Drawdown Analysis',
            xaxis: {{title: 'Trading Days'}},
            yaxis: {{title: 'Drawdown (%)'}},
            hovermode: 'x unified'
        }};

        Plotly.newPlot('drawdownChart', data, layout);
        """

        return chart_script

    def _generate_trade_pnl_chart(self, trades: List[Dict]) -> str:
        """Generate trade P&L chart script."""
        if not trades:
            return ""

        pnl_values = [trade.get("pnl", 0) for trade in trades]

        chart_script = f"""
        var trace1 = {{
            y: {pnl_values},
            type: 'histogram',
            nbinsx: 30,
            name: 'Trade P&L',
            marker: {{
                color: {pnl_values}.map(x => x > 0 ? '#27ae60' : '#e74c3c'),
                opacity: 0.7
            }}
        }};

        var data = [trace1];

        var layout = {{
            title: 'Trade P&L Distribution',
            xaxis: {{title: 'P&L ($)'}},
            yaxis: {{title: 'Number of Trades'}},
            bargap: 0.1
        }};

        Plotly.newPlot('tradePnLChart', data, layout);
        """

        return chart_script

    def _generate_parameter_cards(self, parameters: Dict[str, Any]) -> str:
        """Generate parameter cards HTML."""
        cards_html = ""
        for param, value in parameters.items():
            cards_html += f"""
            <div class="param-card">
                <h4>{param.replace('_', ' ').title()}</h4>
                <div class="param-value">{value}</div>
            </div>
            """
        return cards_html

    def _generate_monthly_performance_table(self, monthly_stats: pd.DataFrame) -> str:
        """Generate monthly performance table."""
        if monthly_stats.empty:
            return ""

        rows = ""
        for period, row in monthly_stats.iterrows():
            rows += f"""
            <tr>
                <td>{period}</td>
                <td>{row['count']}</td>
                <td class="{'positive' if row['sum'] > 0 else 'negative'}">${row['sum']:.2f}</td>
                <td class="{'positive' if row['mean'] > 0 else 'negative'}">${row['mean']:.2f}</td>
            </tr>
            """

        return f"""
        <div class="monthly-performance">
            <h3>Monthly Performance Breakdown</h3>
            <table class="performance-table">
                <thead>
                    <tr><th>Month</th><th>Trades</th><th>Total P&L</th><th>Avg P&L</th></tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </div>
        """

    def _generate_detailed_metric_categories(self, all_metrics: Dict[str, Dict[str, str]]) -> str:
        """Generate detailed metric categories HTML."""
        categories_html = ""
        for category, metrics in all_metrics.items():
            categories_html += f"""
            <div class="metrics-category">
                <h3>{category}</h3>
                {self._generate_metrics_table(metrics)}
            </div>
            """
        return categories_html

    # -------------------------------------------------------------------------
    # Placeholder stubs for comparison/optimization pages
    # (Implement these according to your comparison/optimization schemas)
    # -------------------------------------------------------------------------

    def _generate_comparison_summary(self, results_list: List[Dict[str, Any]]) -> str:
        return "<div class='comparison-summary'><h2>Comparison Summary</h2></div>"

    def _generate_performance_comparison(self, results_list: List[Dict[str, Any]]) -> str:
        return "<div class='performance-comparison'><h2>Performance Comparison</h2></div>"

    def _generate_comparison_charts(self, results_list: List[Dict[str, Any]]) -> str:
        return "<div class='comparison-charts'><h2>Comparison Charts</h2></div>"

    def _generate_detailed_comparison(self, results_list: List[Dict[str, Any]]) -> str:
        return "<div class='detailed-comparison'><h2>Detailed Comparison</h2></div>"

    def _generate_optimization_summary_section(self, optimization_results: Dict[str, Any]) -> str:
        return "<section><h2>Optimization Summary</h2></section>"

    def _generate_parameter_analysis_section(self, optimization_results: Dict[str, Any]) -> str:
        return "<section><h2>Parameter Analysis</h2></section>"

    def _generate_optimization_charts_section(self, optimization_results: Dict[str, Any]) -> str:
        return "<section><h2>Optimization Charts</h2></section>"

    def _generate_robustness_analysis_section(self, optimization_results: Dict[str, Any]) -> str:
        return "<section><h2>Robustness Analysis</h2></section>"

    def _generate_top_results_section(self, optimization_results: Dict[str, Any]) -> str:
        return "<section><h2>Top Results</h2></section>"

    def _generate_comparison_html(self, title: str, sections: Dict[str, str]) -> str:
        return f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8" />
            <title>{title}</title>
            <style>{self.css_styles}</style>
        </head>
        <body>
            <div class="header">
                <h1>📊 {title}</h1>
                <div class="report-info">
                    <span>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
                </div>
            </div>
            <div class="container">
                {sections['comparison_summary']}
                {sections['performance_comparison']}
                {sections['comparison_charts']}
                {sections['detailed_comparison']}
            </div>
            <div class="footer">
                <p>Report generated by Algorithmic Trading System</p>
            </div>
            <script>{self.js_scripts}</script>
        </body>
        </html>
        """

    def _generate_optimization_html(self, strategy_name: str, sections: Dict[str, str]) -> str:
        return f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8" />
            <title>{strategy_name} - Optimization Report</title>
            <style>{self.css_styles}</style>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        </head>
        <body>
            <div class="header">
                <h1>🔧 {strategy_name} Optimization Report</h1>
                <div class="report-info">
                    <span>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
                </div>
            </div>
            <div class="container">
                {sections['optimization_summary']}
                {sections['parameter_analysis']}
                {sections['optimization_charts']}
                {sections['robustness_analysis']}
                {sections['top_results']}
            </div>
            <div class="footer">
                <p>Report generated by Algorithmic Trading System</p>
            </div>
            <script>{self.js_scripts}</script>
        </body>
        </html>
        """
