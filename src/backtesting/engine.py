"""Backtesting engine for testing trading strategies."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import logging
from dataclasses import dataclass

from ..strategies.base_strategy import BaseStrategy, SignalType, PositionType, Trade
from ..utils.helpers import print_success, print_warning, print_error, print_info, format_number, format_percentage
# Phase 1 Enhanced Execution Import
try:
    from .enhanced_execution import SimpleEnhancedBacktest
except ImportError:
    SimpleEnhancedBacktest = None

from .metrics import PerformanceMetrics


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 100000.0
    commission_per_trade: float = 0.0
    commission_pct: float = 0.001  # 0.1% commission
    slippage_pct: float = 0.001   # 0.1% slippage
    margin_requirement: float = 1.0  # 1.0 = no margin, 0.5 = 2:1 margin
    risk_free_rate: float = 0.02  # 2% annual risk-free rate
    
    # Risk management
    max_positions: int = 10
    max_position_size_pct: float = 0.2  # Max 20% of capital per position
    daily_loss_limit_pct: float = 0.05  # Stop trading if daily loss > 5%
    total_loss_limit_pct: float = 0.20  # Stop trading if total loss > 20%
    
    # Data settings
    benchmark_ticker: str = "SPY"


class BacktestingEngine:
    """
    Comprehensive backtesting engine for trading strategies.
    
    Features:
    - Realistic transaction costs and slippage
    - Position sizing and risk management
    - Performance metrics calculation
    - Trade tracking and analysis
    """
    
    def __init__(self, config: BacktestConfig = None):
        """
        Initialize the backtesting engine.
        
        Args:
            config: Backtesting configuration
        """
        self.config = config or BacktestConfig()
        self.logger = logging.getLogger(__name__)
        
        # Trading state
        self.current_capital = self.config.initial_capital
        self.positions: Dict[str, int] = {}  # ticker -> position size
        self.position_values: Dict[str, float] = {}  # ticker -> position value
        self.trades: List[Trade] = []
        self.daily_returns: List[float] = []
        self.equity_curve: List[float] = []
        self.drawdown_curve: List[float] = []
        
        # Performance tracking
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_commission = 0.0
        self.total_slippage = 0.0
        
        # Risk management flags
        self.risk_breach = False
        self.trading_halted = False
        self.halt_reason = ""
        
        self.logger.info("Backtesting engine initialized")
    
    def run_backtest(self, strategy: BaseStrategy, data: pd.DataFrame, 
                    benchmark_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Run a complete backtest on the given strategy and data.
        
        Args:
            strategy: Trading strategy to test
            data: Historical market data with OHLCV columns
            benchmark_data: Benchmark data for comparison (optional)
            
        Returns:
            Dictionary with backtest results and performance metrics
        """
        print_info(f"🚀 Starting backtest for strategy: {strategy.name}")
        
        # Reset state
        self._reset_state()
        strategy.reset()
        
        # Validate data
        if not self._validate_data(data):
            print_error("Data validation failed")
            return {}
        
        # Add strategy-specific technical indicators
        enriched_data = strategy.add_technical_indicators(data.copy())
        
        # Generate signals
        print_info("📊 Generating signals...")
        signals_data = strategy.generate_signals(enriched_data)
        
        # Execute backtest
        print_info("⚡ Executing backtest...")
        self._execute_backtest(strategy, signals_data)
        
        # Calculate performance metrics
        print_info("📈 Calculating performance metrics...")
        performance_metrics = self._calculate_performance_metrics(signals_data, benchmark_data)
        
        # Compile results
        results = {
            'strategy_name': strategy.name,
            'strategy_parameters': strategy.parameters,
            'config': self.config,
            'performance_metrics': performance_metrics,
            'trades': [trade.to_dict() for trade in self.trades],
            'equity_curve': self.equity_curve.copy(),
            'daily_returns': self.daily_returns.copy(),
            'drawdown_curve': self.drawdown_curve.copy(),
            'final_capital': self.current_capital,
            'total_return_pct': ((self.current_capital - self.config.initial_capital) / self.config.initial_capital) * 100,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': (self.winning_trades / max(self.total_trades, 1)) * 100,
            'total_commission': self.total_commission,
            'total_slippage': self.total_slippage,
            'risk_breach': self.risk_breach,
            'trading_halted': self.trading_halted,
            'halt_reason': self.halt_reason
        }
        
        print_success(f"✅ Backtest completed: {self.total_trades} trades, "
                     f"{results['total_return_pct']:.2f}% return")
        
        return results
    
    def _reset_state(self):
        """Reset the backtesting state."""
        self.current_capital = self.config.initial_capital
        self.positions.clear()
        self.position_values.clear()
        self.trades.clear()
        self.daily_returns.clear()
        self.equity_curve.clear()
        self.drawdown_curve.clear()
        
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_commission = 0.0
        self.total_slippage = 0.0
        
        self.risk_breach = False
        self.trading_halted = False
        self.halt_reason = ""
    
    def _validate_data(self, data: pd.DataFrame) -> bool:
        """Validate the input data."""
        required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            print_error(f"Missing required columns: {missing_columns}")
            return False
        
        if len(data) < 50:
            print_warning("Very limited data for backtesting (< 50 periods)")
        
        # Check for data quality issues
        if data['Close'].isnull().sum() > len(data) * 0.1:
            print_warning("High percentage of missing price data")
        
        return True
    
    def _execute_backtest(self, strategy: BaseStrategy, data: pd.DataFrame):
        """Execute the main backtesting loop."""
        prev_capital = self.config.initial_capital
        peak_capital = self.config.initial_capital
        
        for i in range(len(data)):
            if self.trading_halted:
                break
            
            current_row = data.iloc[i]
            current_date = current_row['Date']
            current_price = current_row['Close']
            
            # Update position values
            self._update_position_values(current_row)
            
            # Calculate current portfolio value
            portfolio_value = self._calculate_portfolio_value()
            self.current_capital = portfolio_value
            
            # Risk management checks
            if self._check_risk_limits(prev_capital):
                continue
            
            # Check for risk management signals (stop losses, etc.)
            risk_signal = strategy.risk_management(data.iloc[:i+1], current_row)
            if risk_signal and strategy.open_trades:
                self._execute_exit_signal(strategy, current_row, "Risk Management")
            
            # Check strategy exit logic
            if strategy.exit_logic(current_row, data.iloc[:i+1]) and strategy.open_trades:
                self._execute_exit_signal(strategy, current_row, "Strategy Exit")
            
            # Process trading signals
            signal = current_row.get('signal', SignalType.HOLD.value)
            if signal != SignalType.HOLD.value:
                if strategy.validate_signal(current_row, data.iloc[:i+1]):
                    if strategy.entry_logic(current_row, data.iloc[:i+1]):
                        self._execute_signal(strategy, current_row, signal)
            
            # Update performance tracking
            daily_return = (portfolio_value - prev_capital) / prev_capital if prev_capital > 0 else 0
            self.daily_returns.append(daily_return)
            self.equity_curve.append(portfolio_value)
            
            # Update drawdown
            peak_capital = max(peak_capital, portfolio_value)
            drawdown = (peak_capital - portfolio_value) / peak_capital
            self.drawdown_curve.append(drawdown)
            
            prev_capital = portfolio_value
    
    def _execute_signal(self, strategy: BaseStrategy, signal_row: pd.Series, signal: int):
        """Execute a trading signal."""
        ticker = signal_row.get('Ticker', 'UNKNOWN')
        current_price = signal_row['Close']
        current_date = signal_row['Date']
        
        # Calculate position size
        position_size = strategy.calculate_position_size(
            data=pd.DataFrame([signal_row]), 
            signal_row=signal_row, 
            account_value=self.current_capital
        )
        
        if position_size <= 0:
            return
        
        # Apply position size limits
        max_position_value = self.current_capital * self.config.max_position_size_pct
        max_shares = int(max_position_value / current_price)
        position_size = min(position_size, max_shares)
        
        if position_size <= 0:
            return
        
        # Check if we can afford the position
        position_value = position_size * current_price
        commission = self._calculate_commission(position_value)
        slippage = self._calculate_slippage(position_value)
        total_cost = position_value + commission + slippage
        
        if total_cost > self.current_capital:
            # Reduce position size to fit available capital
            available_capital = self.current_capital * 0.95  # Leave some buffer
            adjusted_position_value = available_capital - commission - slippage
            position_size = max(1, int(adjusted_position_value / current_price))
            
            if position_size * current_price + commission + slippage > self.current_capital:
                return  # Cannot afford even 1 share
        
        # Apply slippage to execution price
        if signal == SignalType.BUY.value:
            execution_price = current_price * (1 + self.config.slippage_pct)
            position_type = PositionType.LONG
        else:  # SELL
            execution_price = current_price * (1 - self.config.slippage_pct)
            position_type = PositionType.SHORT
        
        # Create and execute trade
        trade = Trade(
            ticker=ticker,
            entry_date=current_date,
            entry_price=execution_price,
            quantity=position_size,
            position_type=position_type,
            strategy_name=strategy.name
        )
        
        # Update capital and positions
        trade_value = position_size * execution_price
        commission = self._calculate_commission(trade_value)
        slippage_cost = abs(execution_price - current_price) * position_size
        
        self.current_capital -= (trade_value + commission)
        self.total_commission += commission
        self.total_slippage += slippage_cost
        self.total_trades += 1
        
        # Update positions
        current_position = self.positions.get(ticker, 0)
        if position_type == PositionType.LONG:
            self.positions[ticker] = current_position + position_size
        else:
            self.positions[ticker] = current_position - position_size
        
        # Update strategy state
        strategy.update_position(trade)
        
        self.logger.info(f"Executed {position_type.name} trade: {position_size} shares of {ticker} @ ${execution_price:.2f}")
    
    def _execute_exit_signal(self, strategy: BaseStrategy, current_row: pd.Series, exit_reason: str):
        """Execute exit signal to close positions."""
        current_price = current_row['Close']
        current_date = current_row['Date']
        
        # Apply slippage to exit price
        if strategy.current_position == PositionType.LONG:
            exit_price = current_price * (1 - self.config.slippage_pct)
        else:
            exit_price = current_price * (1 + self.config.slippage_pct)
        
        # Close all open trades
        for trade in strategy.open_trades[:]:
            trade.close_trade(current_date, exit_price, exit_reason)
            
            # Calculate P&L and update capital
            trade_pnl = trade.pnl
            commission = self._calculate_commission(trade.quantity * exit_price)
            slippage_cost = abs(exit_price - current_price) * trade.quantity
            
            net_pnl = trade_pnl - commission - slippage_cost
            self.current_capital += (trade.quantity * exit_price) + net_pnl
            
            self.total_commission += commission
            self.total_slippage += slippage_cost
            
            # Track win/loss
            if trade_pnl > 0:
                self.winning_trades += 1
            else:
                self.losing_trades += 1
            
            self.trades.append(trade)
            
            # Update positions
            ticker = trade.ticker
            if trade.position_type == PositionType.LONG:
                self.positions[ticker] = self.positions.get(ticker, 0) - trade.quantity
            else:
                self.positions[ticker] = self.positions.get(ticker, 0) + trade.quantity
        
        # Update strategy state
        strategy.close_position(current_date, exit_price, exit_reason)
        
        self.logger.info(f"Closed positions: {exit_reason}")
    
    def _update_position_values(self, current_row: pd.Series):
        """Update the current value of all positions."""
        current_price = current_row['Close']
        ticker = current_row.get('Ticker', 'UNKNOWN')
        
        if ticker in self.positions and self.positions[ticker] != 0:
            self.position_values[ticker] = self.positions[ticker] * current_price
    
    def _calculate_portfolio_value(self) -> float:
        """Calculate current portfolio value."""
        cash = self.current_capital
        position_value = sum(self.position_values.values())
        return cash + position_value
    
    def _calculate_commission(self, trade_value: float) -> float:
        """Calculate commission for a trade."""
        pct_commission = trade_value * self.config.commission_pct
        return self.config.commission_per_trade + pct_commission
    
    def _calculate_slippage(self, trade_value: float) -> float:
        """Calculate slippage cost for a trade."""
        return trade_value * self.config.slippage_pct
    
    def _check_risk_limits(self, prev_capital: float) -> bool:
        """Check if risk limits have been breached."""
        current_value = self._calculate_portfolio_value()
        
        # Daily loss limit
        if prev_capital > 0:
            daily_loss_pct = (prev_capital - current_value) / prev_capital
            if daily_loss_pct > self.config.daily_loss_limit_pct:
                self.risk_breach = True
                self.trading_halted = True
                self.halt_reason = f"Daily loss limit exceeded: {daily_loss_pct:.2%}"
                print_warning(f"Trading halted: {self.halt_reason}")
                return True
        
        # Total loss limit
        total_loss_pct = (self.config.initial_capital - current_value) / self.config.initial_capital
        if total_loss_pct > self.config.total_loss_limit_pct:
            self.risk_breach = True
            self.trading_halted = True
            self.halt_reason = f"Total loss limit exceeded: {total_loss_pct:.2%}"
            print_warning(f"Trading halted: {self.halt_reason}")
            return True
        
        return False
    
    def _calculate_performance_metrics(self, data: pd.DataFrame, 
                                     benchmark_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics."""
        if not self.equity_curve or not self.daily_returns:
            return {}
        
        metrics_calculator = PerformanceMetrics(
            returns=self.daily_returns,
            equity_curve=self.equity_curve,
            trades=self.trades,
            risk_free_rate=self.config.risk_free_rate
        )
        
        # Calculate all performance metrics
        metrics = metrics_calculator.calculate_all_metrics()
        
        # Add benchmark comparison if available
        if benchmark_data is not None:
            benchmark_returns = benchmark_data['Close'].pct_change().dropna().tolist()
            if len(benchmark_returns) == len(self.daily_returns):
                metrics['benchmark_comparison'] = metrics_calculator.compare_to_benchmark(benchmark_returns)
        
        return metrics


# Execution Steps:
# 1. Place this file in src/backtesting/engine.py
# 2. The engine provides realistic backtesting with transaction costs and slippage
# 3. Usage example:
#    from src.backtesting.engine import BacktestingEngine, BacktestConfig
#    from src.strategies.strategy_registry import create_strategy
#    from src.data.downloader import DataDownloader
#    
#    # Load data
#    downloader = DataDownloader()
#    data = downloader.load_data('AAPL', '1d')
#    
#    # Create strategy
#    strategy = create_strategy('MovingAverageCrossover', {
#        'fast_period': 10, 'slow_period': 20
#    })
#    
#    # Configure backtest
#    config = BacktestConfig(
#        initial_capital=100000,
#        commission_pct=0.001,
#        slippage_pct=0.001
#    )
#    
#    # Run backtest
#    engine = BacktestingEngine(config)
#    results = engine.run_backtest(strategy, data)
#    
#    print(f"Total Return: {results['total_return_pct']:.2f}%")
#    print(f"Win Rate: {results['win_rate']:.2f}%")
# 4. Includes comprehensive risk management and position sizing
# 5. Ready for integration with the performance metrics system
    
    def run_enhanced_backtest(self, strategy, data: pd.DataFrame, 
                             use_enhanced_execution: bool = True) -> Dict[str, Any]:
        """Enhanced backtest method with Phase 1 improvements."""
        if use_enhanced_execution and SimpleEnhancedBacktest is not None:
            print("Running enhanced backtest with realistic execution...")
            
            # Generate signals using your existing strategy  
            try:
                enriched_data = strategy.add_technical_indicators(data.copy())
                signals_data = strategy.generate_signals(enriched_data)
                
                # Extract just Date and signal columns
                if 'signal' in signals_data.columns:
                    signals_df = signals_data[['Date', 'signal']].copy()
                else:
                    signals_df = pd.DataFrame({
                        'Date': data['Date'],
                        'signal': 0  # Default to no signal
                    })
                
                # Run enhanced backtest
                enhanced_backtest = SimpleEnhancedBacktest(
                    initial_capital=self.config.initial_capital
                )
                
                results = enhanced_backtest.run_backtest(signals_df, data)
                
                # Add compatibility fields for your existing reporting
                results.update({
                    'strategy_name': getattr(strategy, 'name', 'Unknown'),
                    'strategy_parameters': getattr(strategy, 'parameters', {}),
                    'config': self.config,
                    'trades': results.get('fills', []),
                    'daily_returns': [],
                    'drawdown_curve': [],
                    'winning_trades': len([f for f in results.get('fills', []) if f.get('side') == 'SELL']),
                    'losing_trades': 0,
                    'win_rate': 0.0,
                    'total_commission': sum(f.get('commission', 0) for f in results.get('fills', [])),
                    'total_slippage': sum(f.get('slippage', 0) for f in results.get('fills', [])),
                    'risk_breach': False,
                    'trading_halted': False,
                    'halt_reason': ""
                })
                
                print(f"Enhanced backtest completed: {results.get('total_fills', 0)} fills, "
                      f"{results.get('total_return_pct', 0):.2f}% return")
                
                return results
                
            except Exception as e:
                print(f"Enhanced backtest failed ({str(e)}), falling back to original...")
                return self.run_backtest(strategy, data)
        else:
            if SimpleEnhancedBacktest is None:
                print("Enhanced execution not available, using original engine...")
            # Fall back to original method
            return self.run_backtest(strategy, data)
