"""Moving Average Crossover Strategy Implementation."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from .base_strategy import BaseStrategy, SignalType, PositionType


class MovingAverageCrossoverStrategy(BaseStrategy):
    """
    Moving Average Crossover Strategy.
    
    Generates BUY signals when fast MA crosses above slow MA,
    and SELL signals when fast MA crosses below slow MA.
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        """
        Initialize Moving Average strategy.
        
        Parameters:
            fast_period (int): Period for fast moving average (default: 10)
            slow_period (int): Period for slow moving average (default: 20)
            ma_type (str): Type of MA - 'SMA' or 'EMA' (default: 'SMA')
            position_size_pct (float): Position size as % of account (default: 0.95)
            stop_loss_pct (float): Stop loss percentage (default: 0.05)
            take_profit_pct (float): Take profit percentage (default: 0.10)
        """
        default_params = {
            'fast_period': 10,
            'slow_period': 20,
            'ma_type': 'SMA',  # 'SMA' or 'EMA'
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.05,
            'take_profit_pct': 0.10
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="MovingAverageCrossover", parameters=default_params)
        
        # Strategy metadata
        self.description = f"MA Crossover: {self.parameters['fast_period']}/{self.parameters['slow_period']} {self.parameters['ma_type']}"
        self.version = "1.0"
        self.author = "AlgoTrading System"
        
        # Validate parameters
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate strategy parameters."""
        fast = self.parameters['fast_period']
        slow = self.parameters['slow_period']
        
        if fast >= slow:
            raise ValueError(f"Fast period ({fast}) must be less than slow period ({slow})")
        
        if fast < 1 or slow < 1:
            raise ValueError("Moving average periods must be positive integers")
        
        if self.parameters['ma_type'] not in ['SMA', 'EMA']:
            raise ValueError("MA type must be 'SMA' or 'EMA'")
        
        if not 0 < self.parameters['position_size_pct'] <= 1:
            raise ValueError("Position size percentage must be between 0 and 1")
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add moving averages to the data."""
        result_df = data.copy()
        
        fast_period = self.parameters['fast_period']
        slow_period = self.parameters['slow_period']
        ma_type = self.parameters['ma_type']
        
        # Calculate moving averages
        if ma_type == 'SMA':
            result_df[f'MA_Fast_{fast_period}'] = result_df['Close'].rolling(window=fast_period).mean()
            result_df[f'MA_Slow_{slow_period}'] = result_df['Close'].rolling(window=slow_period).mean()
        else:  # EMA
            result_df[f'MA_Fast_{fast_period}'] = result_df['Close'].ewm(span=fast_period).mean()
            result_df[f'MA_Slow_{slow_period}'] = result_df['Close'].ewm(span=slow_period).mean()
        
        # Calculate MA difference and percentage
        result_df['MA_Diff'] = result_df[f'MA_Fast_{fast_period}'] - result_df[f'MA_Slow_{slow_period}']
        result_df['MA_Diff_Pct'] = (result_df['MA_Diff'] / result_df[f'MA_Slow_{slow_period}']) * 100
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals based on MA crossover."""
        # Add technical indicators if not present
        if f"MA_Fast_{self.parameters['fast_period']}" not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        fast_col = f"MA_Fast_{self.parameters['fast_period']}"
        slow_col = f"MA_Slow_{self.parameters['slow_period']}"
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        # Ensure we have enough data
        min_periods = max(self.parameters['fast_period'], self.parameters['slow_period'])
        if len(result_df) < min_periods + 1:
            self.logger.warning(f"Insufficient data for strategy. Need at least {min_periods + 1} periods.")
            return result_df
        
        # Calculate crossover signals
        for i in range(min_periods, len(result_df)):
            current_fast = result_df.iloc[i][fast_col]
            current_slow = result_df.iloc[i][slow_col]
            prev_fast = result_df.iloc[i-1][fast_col]
            prev_slow = result_df.iloc[i-1][slow_col]
            
            # Skip if any MA values are NaN
            if pd.isna(current_fast) or pd.isna(current_slow) or pd.isna(prev_fast) or pd.isna(prev_slow):
                continue
            
            current_price = result_df.iloc[i]['Close']
            
            # Bullish crossover: fast MA crosses above slow MA
            if prev_fast <= prev_slow and current_fast > current_slow:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                
                # Signal strength based on MA separation
                ma_separation = abs(current_fast - current_slow) / current_slow
                signal_strength = min(ma_separation * 10, 1.0)  # Scale to 0-1
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = signal_strength
                
                # Set entry price, stop loss, and take profit
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 - self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
            
            # Bearish crossover: fast MA crosses below slow MA
            elif prev_fast >= prev_slow and current_fast < current_slow:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                
                # Signal strength based on MA separation
                ma_separation = abs(current_fast - current_slow) / current_slow
                signal_strength = min(ma_separation * 10, 1.0)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = signal_strength
                
                # Set entry price, stop loss, and take profit for short position
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 + self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 - self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
        
        self.logger.info(f"Generated {self.signals_generated} signals for {self.name}")
        return result_df
    
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series, account_value: float) -> int:
        """Calculate position size based on account value and risk parameters."""
        entry_price = signal_row.get('entry_price', signal_row.get('Close', 0))
        
        if entry_price <= 0:
            return 0
        
        # Calculate position size based on percentage of account value
        position_value = account_value * self.parameters['position_size_pct']
        position_size = int(position_value / entry_price)
        
        # Ensure minimum position size of 1 if we have enough capital
        if position_size == 0 and account_value >= entry_price:
            position_size = 1
        
        return position_size
    
    def entry_logic(self, signal_row: pd.Series, data: pd.DataFrame) -> bool:
        """Additional entry logic for MA crossover strategy."""
        # Only enter if we have a clear signal with reasonable strength
        signal_strength = signal_row.get('signal_strength', 0)
        
        # Require minimum signal strength
        if signal_strength < 0.1:
            return False
        
        # Check if price is not too far from MAs (avoid late entries)
        fast_col = f"MA_Fast_{self.parameters['fast_period']}"
        close_price = signal_row.get('Close', 0)
        fast_ma = signal_row.get(fast_col, 0)
        
        if fast_ma > 0:
            price_deviation = abs(close_price - fast_ma) / fast_ma
            if price_deviation > 0.05:  # 5% deviation threshold
                return False
        
        return True
    
    def risk_management(self, data: pd.DataFrame, current_row: pd.Series) -> Optional[SignalType]:
        """Enhanced risk management for MA strategy."""
        base_risk_signal = super().risk_management(data, current_row)
        if base_risk_signal:
            return base_risk_signal
        
        if not self.open_trades:
            return None
        
        current_price = current_row.get('Close', 0)
        if current_price <= 0:
            return None
        
        # Check for MA-based exit signals
        fast_col = f"MA_Fast_{self.parameters['fast_period']}"
        slow_col = f"MA_Slow_{self.parameters['slow_period']}"
        
        fast_ma = current_row.get(fast_col, 0)
        slow_ma = current_row.get(slow_col, 0)
        
        if fast_ma <= 0 or slow_ma <= 0:
            return None
        
        # Exit long positions if fast MA goes below slow MA
        if self.current_position == PositionType.LONG and fast_ma < slow_ma:
            return SignalType.SELL
        
        # Exit short positions if fast MA goes above slow MA
        if self.current_position == PositionType.SHORT and fast_ma > slow_ma:
            return SignalType.BUY
        
        return None
    
    def get_strategy_summary(self) -> Dict[str, Any]:
        """Get strategy-specific summary information."""
        base_info = self.get_strategy_info()
        
        ma_info = {
            'fast_ma_period': self.parameters['fast_period'],
            'slow_ma_period': self.parameters['slow_period'],
            'ma_type': self.parameters['ma_type'],
            'position_size_pct': self.parameters['position_size_pct'],
            'stop_loss_pct': self.parameters['stop_loss_pct'],
            'take_profit_pct': self.parameters['take_profit_pct']
        }
        
        base_info.update(ma_info)
        return base_info


# Alternative: Simple Moving Average Strategy (single MA)
class SimpleMovingAverageStrategy(BaseStrategy):
    """
    Simple Moving Average Strategy.
    
    BUY when price crosses above MA, SELL when price crosses below MA.
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        default_params = {
            'ma_period': 20,
            'ma_type': 'SMA',
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.05,
            'take_profit_pct': 0.10
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="SimpleMovingAverage", parameters=default_params)
        self.description = f"Price vs {self.parameters['ma_period']}-period {self.parameters['ma_type']}"
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add moving average to the data."""
        result_df = data.copy()
        
        ma_period = self.parameters['ma_period']
        ma_type = self.parameters['ma_type']
        
        if ma_type == 'SMA':
            result_df[f'MA_{ma_period}'] = result_df['Close'].rolling(window=ma_period).mean()
        else:  # EMA
            result_df[f'MA_{ma_period}'] = result_df['Close'].ewm(span=ma_period).mean()
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on price vs MA crossover."""
        if f"MA_{self.parameters['ma_period']}" not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        ma_col = f"MA_{self.parameters['ma_period']}"
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        # Generate signals
        for i in range(1, len(result_df)):
            current_price = result_df.iloc[i]['Close']
            prev_price = result_df.iloc[i-1]['Close']
            current_ma = result_df.iloc[i][ma_col]
            prev_ma = result_df.iloc[i-1][ma_col]
            
            if pd.isna(current_ma) or pd.isna(prev_ma):
                continue
            
            # Bullish crossover: price crosses above MA
            if prev_price <= prev_ma and current_price > current_ma:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = 0.8
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 - self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
            
            # Bearish crossover: price crosses below MA
            elif prev_price >= prev_ma and current_price < current_ma:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = 0.8
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 + self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 - self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
        
        return result_df
    
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series, account_value: float) -> int:
        """Calculate position size."""
        entry_price = signal_row.get('entry_price', signal_row.get('Close', 0))
        
        if entry_price <= 0:
            return 0
        
        position_value = account_value * self.parameters['position_size_pct']
        position_size = int(position_value / entry_price)
        
        if position_size == 0 and account_value >= entry_price:
            position_size = 1
        
        return position_size


# Execution Steps:
# 1. Place this file in src/strategies/moving_average.py
# 2. This provides two concrete strategy implementations:
#    - MovingAverageCrossoverStrategy: Uses two MAs (fast/slow crossover)
#    - SimpleMovingAverageStrategy: Price vs single MA crossover
# 3. Usage example:
#    from src.strategies.moving_average import MovingAverageCrossoverStrategy
#    
#    # Create strategy with custom parameters
#    strategy = MovingAverageCrossoverStrategy({
#        'fast_period': 5,
#        'slow_period': 15,
#        'ma_type': 'EMA',
#        'position_size_pct': 0.9
#    })
#    
#    # Generate signals
#    signals = strategy.generate_signals(data)
# 4. Both strategies include proper risk management and position sizing
# 5. Ready to be used by the backtesting engine we'll create next