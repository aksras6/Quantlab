"""Performance metrics calculation for backtesting results."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

from ..strategies.base_strategy import Trade


class PerformanceMetrics:
    """
    Comprehensive performance metrics calculator for trading strategies.
    
    Calculates all standard trading metrics including:
    - Returns and volatility
    - Risk-adjusted returns (Sharpe, Sortino, Calmar)
    - Drawdown analysis
    - Trade analysis
    - Benchmark comparison
    """
    
    def __init__(self, returns: List[float], equity_curve: List[float], 
                 trades: List[Trade], risk_free_rate: float = 0.02):
        """
        Initialize metrics calculator.
        
        Args:
            returns: List of daily returns
            equity_curve: List of portfolio values over time
            trades: List of completed trades
            risk_free_rate: Annual risk-free rate for Sharpe ratio calculation
        """
        self.returns = np.array(returns)
        self.equity_curve = np.array(equity_curve)
        self.trades = trades
        self.risk_free_rate = risk_free_rate
        self.logger = logging.getLogger(__name__)
        
        # Filter out NaN and infinite values
        self.returns = self.returns[np.isfinite(self.returns)]
        
        # Convert trades to DataFrame for easier analysis
        if trades:
            self.trades_df = pd.DataFrame([trade.to_dict() for trade in trades])
        else:
            self.trades_df = pd.DataFrame()
    
    def calculate_all_metrics(self) -> Dict[str, Any]:
        """Calculate all performance metrics."""
        metrics = {}
        
        # Basic return metrics
        metrics.update(self._calculate_return_metrics())
        
        # Risk metrics
        metrics.update(self._calculate_risk_metrics())
        
        # Risk-adjusted return metrics
        metrics.update(self._calculate_risk_adjusted_metrics())
        
        # Drawdown metrics
        metrics.update(self._calculate_drawdown_metrics())
        
        # Trade analysis metrics
        metrics.update(self._calculate_trade_metrics())
        
        # Additional performance metrics
        metrics.update(self._calculate_additional_metrics())
        
        return metrics
    
    def _calculate_return_metrics(self) -> Dict[str, float]:
        """Calculate basic return metrics."""
        if len(self.equity_curve) == 0:
            return {}
        
        initial_capital = self.equity_curve[0]
        final_capital = self.equity_curve[-1]
        
        # Total return
        total_return = (final_capital - initial_capital) / initial_capital
        
        # Annualized return
        trading_days = len(self.equity_curve)
        years = trading_days / 252  # Assuming 252 trading days per year
        annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        
        # Average daily return
        avg_daily_return = np.mean(self.returns) if len(self.returns) > 0 else 0
        
        # Cumulative return
        cumulative_returns = np.cumprod(1 + self.returns) - 1 if len(self.returns) > 0 else [0]
        
        return {
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'annualized_return': annualized_return,
            'annualized_return_pct': annualized_return * 100,
            'avg_daily_return': avg_daily_return,
            'avg_daily_return_pct': avg_daily_return * 100,
            'final_capital': final_capital,
            'trading_days': trading_days,
            'years': years
        }
    
    def _calculate_risk_metrics(self) -> Dict[str, float]:
        """Calculate risk metrics."""
        if len(self.returns) == 0:
            return {}
        
        # Volatility (standard deviation of returns)
        daily_volatility = np.std(self.returns, ddof=1)
        annualized_volatility = daily_volatility * np.sqrt(252)
        
        # Downside deviation
        negative_returns = self.returns[self.returns < 0]
        downside_deviation = np.std(negative_returns, ddof=1) if len(negative_returns) > 0 else 0
        annualized_downside_deviation = downside_deviation * np.sqrt(252)
        
        # Value at Risk (VaR) - 5% VaR
        var_95 = np.percentile(self.returns, 5) if len(self.returns) > 0 else 0
        var_99 = np.percentile(self.returns, 1) if len(self.returns) > 0 else 0
        
        # Conditional Value at Risk (CVaR)
        cvar_95 = np.mean(self.returns[self.returns <= var_95]) if np.sum(self.returns <= var_95) > 0 else 0
        
        # Skewness and Kurtosis
        skewness = self._calculate_skewness()
        kurtosis = self._calculate_kurtosis()
        
        return {
            'daily_volatility': daily_volatility,
            'daily_volatility_pct': daily_volatility * 100,
            'annualized_volatility': annualized_volatility,
            'annualized_volatility_pct': annualized_volatility * 100,
            'downside_deviation': downside_deviation,
            'annualized_downside_deviation': annualized_downside_deviation,
            'var_95': var_95,
            'var_95_pct': var_95 * 100,
            'var_99': var_99,
            'var_99_pct': var_99 * 100,
            'cvar_95': cvar_95,
            'cvar_95_pct': cvar_95 * 100,
            'skewness': skewness,
            'kurtosis': kurtosis
        }
    
    def _calculate_risk_adjusted_metrics(self) -> Dict[str, float]:
        """Calculate risk-adjusted return metrics."""
        if len(self.returns) == 0:
            return {}
        
        avg_return = np.mean(self.returns)
        volatility = np.std(self.returns, ddof=1)
        
        # Daily risk-free rate
        daily_rf_rate = self.risk_free_rate / 252
        
        # Sharpe Ratio
        excess_return = avg_return - daily_rf_rate
        sharpe_ratio = excess_return / volatility if volatility > 0 else 0
        annualized_sharpe = sharpe_ratio * np.sqrt(252)
        
        # Sortino Ratio
        negative_returns = self.returns[self.returns < daily_rf_rate]
        downside_std = np.std(negative_returns - daily_rf_rate, ddof=1) if len(negative_returns) > 0 else volatility
        sortino_ratio = excess_return / downside_std if downside_std > 0 else 0
        annualized_sortino = sortino_ratio * np.sqrt(252)
        
        # Calmar Ratio (Annualized Return / Max Drawdown)
        max_drawdown = self._calculate_max_drawdown()
        calmar_ratio = (avg_return * 252) / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # MAR Ratio (same as Calmar)
        mar_ratio = calmar_ratio
        
        # Information Ratio (assuming benchmark return of 0 for simplicity)
        tracking_error = volatility  # Simplified
        information_ratio = avg_return / tracking_error if tracking_error > 0 else 0
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'annualized_sharpe_ratio': annualized_sharpe,
            'sortino_ratio': sortino_ratio,
            'annualized_sortino_ratio': annualized_sortino,
            'calmar_ratio': calmar_ratio,
            'mar_ratio': mar_ratio,
            'information_ratio': information_ratio,
            'excess_return': excess_return,
            'excess_return_pct': excess_return * 100
        }
    
    def _calculate_drawdown_metrics(self) -> Dict[str, float]:
        """Calculate drawdown metrics."""
        if len(self.equity_curve) == 0:
            return {}
        
        # Calculate running maximum (peak)
        peak = np.maximum.accumulate(self.equity_curve)
        
        # Calculate drawdown
        drawdown = (self.equity_curve - peak) / peak
        
        # Maximum drawdown
        max_drawdown = np.min(drawdown)
        max_drawdown_pct = max_drawdown * 100
        
        # Average drawdown
        negative_drawdowns = drawdown[drawdown < 0]
        avg_drawdown = np.mean(negative_drawdowns) if len(negative_drawdowns) > 0 else 0
        avg_drawdown_pct = avg_drawdown * 100
        
        # Drawdown duration analysis
        drawdown_periods = self._calculate_drawdown_periods(drawdown)
        
        # Recovery factor
        total_return = self._calculate_return_metrics().get('total_return', 0)
        recovery_factor = total_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        return {
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'avg_drawdown': avg_drawdown,
            'avg_drawdown_pct': avg_drawdown_pct,
            'recovery_factor': recovery_factor,
            **drawdown_periods
        }
    
    def _calculate_drawdown_periods(self, drawdown: np.ndarray) -> Dict[str, float]:
        """Calculate drawdown period statistics."""
        if len(drawdown) == 0:
            return {}
        
        # Find drawdown periods
        in_drawdown = drawdown < 0
        drawdown_starts = np.where(np.diff(in_drawdown.astype(int)) == 1)[0] + 1
        drawdown_ends = np.where(np.diff(in_drawdown.astype(int)) == -1)[0] + 1
        
        # Handle edge cases
        if len(drawdown_starts) == 0 and len(drawdown_ends) == 0:
            return {
                'max_drawdown_duration': 0,
                'avg_drawdown_duration': 0,
                'drawdown_periods_count': 0
            }
        
        if len(drawdown_starts) > 0 and (len(drawdown_ends) == 0 or drawdown_starts[-1] > drawdown_ends[-1]):
            drawdown_ends = np.append(drawdown_ends, len(drawdown) - 1)
        
        if len(drawdown_ends) > 0 and (len(drawdown_starts) == 0 or drawdown_ends[0] < drawdown_starts[0]):
            drawdown_starts = np.insert(drawdown_starts, 0, 0)
        
        # Calculate durations
        durations = drawdown_ends - drawdown_starts
        
        return {
            'max_drawdown_duration': np.max(durations) if len(durations) > 0 else 0,
            'avg_drawdown_duration': np.mean(durations) if len(durations) > 0 else 0,
            'drawdown_periods_count': len(durations)
        }
    
    def _calculate_trade_metrics(self) -> Dict[str, Any]:
        """Calculate trade-based metrics."""
        if self.trades_df.empty:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'avg_trade': 0,
                'profit_factor': 0,
                'avg_trade_duration': 0,
                'max_consecutive_wins': 0,
                'max_consecutive_losses': 0
            }
        
        trades = self.trades_df.copy()
        
        # Basic trade counts
        total_trades = len(trades)
        winning_trades = len(trades[trades['pnl'] > 0])
        losing_trades = len(trades[trades['pnl'] < 0])
        breakeven_trades = len(trades[trades['pnl'] == 0])
        
        # Win rate
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        
        # Average trade metrics
        avg_trade = trades['pnl'].mean() if total_trades > 0 else 0
        avg_win = trades[trades['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades[trades['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0
        
        # Profit factor
        gross_profit = trades[trades['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades[trades['pnl'] < 0]['pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf') if gross_profit > 0 else 0
        
        # Trade duration
        trades['entry_date'] = pd.to_datetime(trades['entry_date'])
        trades['exit_date'] = pd.to_datetime(trades['exit_date'])
        trades['duration'] = (trades['exit_date'] - trades['entry_date']).dt.days
        avg_trade_duration = trades['duration'].mean() if total_trades > 0 else 0
        
        # Consecutive wins/losses
        consecutive_stats = self._calculate_consecutive_trades(trades)
        
        # Largest win/loss
        largest_win = trades['pnl'].max() if total_trades > 0 else 0
        largest_loss = trades['pnl'].min() if total_trades > 0 else 0
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'breakeven_trades': breakeven_trades,
            'win_rate': win_rate,
            'loss_rate': (losing_trades / total_trades) * 100 if total_trades > 0 else 0,
            'avg_trade': avg_trade,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'largest_win': largest_win,
            'largest_loss': largest_loss,
            'profit_factor': profit_factor,
            'gross_profit': gross_profit,
            'gross_loss': gross_loss,
            'avg_trade_duration': avg_trade_duration,
            **consecutive_stats
        }
    
    def _calculate_consecutive_trades(self, trades: pd.DataFrame) -> Dict[str, int]:
        """Calculate consecutive wins/losses."""
        if trades.empty:
            return {
                'max_consecutive_wins': 0,
                'max_consecutive_losses': 0,
                'current_streak': 0,
                'current_streak_type': 'none'
            }
        
        # Create win/loss sequence
        win_loss = np.where(trades['pnl'] > 0, 1, np.where(trades['pnl'] < 0, -1, 0))
        
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        current_wins = 0
        current_losses = 0
        
        for result in win_loss:
            if result == 1:  # Win
                current_wins += 1
                current_losses = 0
                max_consecutive_wins = max(max_consecutive_wins, current_wins)
            elif result == -1:  # Loss
                current_losses += 1
                current_wins = 0
                max_consecutive_losses = max(max_consecutive_losses, current_losses)
            else:  # Breakeven
                current_wins = 0
                current_losses = 0
        
        # Current streak
        if len(win_loss) > 0:
            last_result = win_loss[-1]
            if last_result == 1:
                current_streak = current_wins
                current_streak_type = 'wins'
            elif last_result == -1:
                current_streak = current_losses
                current_streak_type = 'losses'
            else:
                current_streak = 1
                current_streak_type = 'breakeven'
        else:
            current_streak = 0
            current_streak_type = 'none'
        
        return {
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'current_streak': current_streak,
            'current_streak_type': current_streak_type
        }
    
    def _calculate_additional_metrics(self) -> Dict[str, float]:
        """Calculate additional performance metrics."""
        if len(self.returns) == 0:
            return {}
        
        # Ulcer Index
        ulcer_index = self._calculate_ulcer_index()
        
        # Pain Index
        pain_index = self._calculate_pain_index()
        
        # Sterling Ratio
        sterling_ratio = self._calculate_sterling_ratio()
        
        # Burke Ratio
        burke_ratio = self._calculate_burke_ratio()
        
        return {
            'ulcer_index': ulcer_index,
            'pain_index': pain_index,
            'sterling_ratio': sterling_ratio,
            'burke_ratio': burke_ratio
        }
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown."""
        if len(self.equity_curve) == 0:
            return 0
        
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (self.equity_curve - peak) / peak
        return np.min(drawdown)
    
    def _calculate_skewness(self) -> float:
        """Calculate skewness of returns."""
        if len(self.returns) < 3:
            return 0
        
        mean_return = np.mean(self.returns)
        std_return = np.std(self.returns, ddof=1)
        
        if std_return == 0:
            return 0
        
        skewness = np.mean(((self.returns - mean_return) / std_return) ** 3)
        return skewness
    
    def _calculate_kurtosis(self) -> float:
        """Calculate kurtosis of returns."""
        if len(self.returns) < 4:
            return 0
        
        mean_return = np.mean(self.returns)
        std_return = np.std(self.returns, ddof=1)
        
        if std_return == 0:
            return 0
        
        kurtosis = np.mean(((self.returns - mean_return) / std_return) ** 4) - 3
        return kurtosis
    
    def _calculate_ulcer_index(self) -> float:
        """Calculate Ulcer Index."""
        if len(self.equity_curve) == 0:
            return 0
        
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (self.equity_curve - peak) / peak
        squared_drawdowns = drawdown ** 2
        ulcer_index = np.sqrt(np.mean(squared_drawdowns))
        return ulcer_index
    
    def _calculate_pain_index(self) -> float:
        """Calculate Pain Index."""
        if len(self.equity_curve) == 0:
            return 0
        
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (self.equity_curve - peak) / peak
        pain_index = np.mean(np.abs(drawdown))
        return pain_index
    
    def _calculate_sterling_ratio(self) -> float:
        """Calculate Sterling Ratio."""
        if len(self.returns) == 0:
            return 0
        
        avg_return = np.mean(self.returns) * 252  # Annualized
        max_drawdown = abs(self._calculate_max_drawdown())
        
        if max_drawdown == 0:
            return float('inf') if avg_return > 0 else 0
        
        return avg_return / max_drawdown
    
    def _calculate_burke_ratio(self) -> float:
        """Calculate Burke Ratio."""
        if len(self.equity_curve) == 0:
            return 0
        
        avg_return = np.mean(self.returns) * 252  # Annualized
        
        # Calculate drawdowns
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (self.equity_curve - peak) / peak
        
        # Burke ratio uses square root of sum of squared drawdowns
        squared_drawdowns = drawdown[drawdown < 0] ** 2
        burke_denominator = np.sqrt(np.sum(squared_drawdowns))
        
        if burke_denominator == 0:
            return float('inf') if avg_return > 0 else 0
        
        return avg_return / burke_denominator
    
    def compare_to_benchmark(self, benchmark_returns: List[float]) -> Dict[str, float]:
        """Compare strategy performance to benchmark."""
        benchmark_returns = np.array(benchmark_returns)
        benchmark_returns = benchmark_returns[np.isfinite(benchmark_returns)]
        
        if len(benchmark_returns) == 0 or len(self.returns) == 0:
            return {}
        
        # Align lengths
        min_length = min(len(self.returns), len(benchmark_returns))
        strategy_returns = self.returns[:min_length]
        benchmark_returns = benchmark_returns[:min_length]
        
        # Calculate benchmark metrics
        benchmark_total_return = np.prod(1 + benchmark_returns) - 1
        benchmark_volatility = np.std(benchmark_returns, ddof=1)
        benchmark_sharpe = (np.mean(benchmark_returns) - self.risk_free_rate/252) / benchmark_volatility if benchmark_volatility > 0 else 0
        
        # Strategy metrics for comparison
        strategy_total_return = np.prod(1 + strategy_returns) - 1
        strategy_volatility = np.std(strategy_returns, ddof=1)
        
        # Alpha and Beta calculation
        covariance = np.cov(strategy_returns, benchmark_returns)[0, 1]
        benchmark_variance = np.var(benchmark_returns, ddof=1)
        
        beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
        alpha = np.mean(strategy_returns) - (self.risk_free_rate/252 + beta * (np.mean(benchmark_returns) - self.risk_free_rate/252))
        
        # Tracking error
        excess_returns = strategy_returns - benchmark_returns
        tracking_error = np.std(excess_returns, ddof=1)
        
        # Information ratio
        information_ratio = np.mean(excess_returns) / tracking_error if tracking_error > 0 else 0
        
        return {
            'benchmark_total_return': benchmark_total_return,
            'benchmark_total_return_pct': benchmark_total_return * 100,
            'benchmark_volatility': benchmark_volatility,
            'benchmark_sharpe_ratio': benchmark_sharpe,
            'alpha': alpha,
            'alpha_pct': alpha * 100,
            'beta': beta,
            'tracking_error': tracking_error,
            'information_ratio': information_ratio,
            'excess_return': strategy_total_return - benchmark_total_return,
            'excess_return_pct': (strategy_total_return - benchmark_total_return) * 100
        }


# Execution Steps:
# 1. Place this file in src/backtesting/metrics.py
# 2. This provides comprehensive performance analysis including:
#    - Return metrics (total, annualized, daily averages)
#    - Risk metrics (volatility, VaR, downside deviation)
#    - Risk-adjusted metrics (Sharpe, Sortino, Calmar ratios)
#    - Drawdown analysis (max DD, duration, recovery)
#    - Trade analysis (win rate, profit factor, consecutive trades)
#    - Advanced metrics (Ulcer Index, Pain Index, etc.)
#    - Benchmark comparison (Alpha, Beta, Information Ratio)
# 3. Usage example:
#    from src.backtesting.metrics import PerformanceMetrics
#    
#    metrics_calc = PerformanceMetrics(
#        returns=daily_returns,
#        equity_curve=portfolio_values,
#        trades=completed_trades,
#        risk_free_rate=0.02
#    )
#    
#    all_metrics = metrics_calc.calculate_all_metrics()
#    print(f"Sharpe Ratio: {all_metrics['annualized_sharpe_ratio']:.2f}")
#    print(f"Max Drawdown: {all_metrics['max_drawdown_pct']:.2f}%")
# 4. Integrates seamlessly with the backtesting engine
# 5. Provides institutional-grade performance analysis