"""RSI-based trading strategy implementation."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from .base_strategy import BaseStrategy, SignalType, PositionType


class RSIStrategy(BaseStrategy):
    """
    RSI (Relative Strength Index) Strategy.
    
    Generates BUY signals when RSI crosses above oversold level,
    and SELL signals when RSI crosses below overbought level.
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        """
        Initialize RSI strategy.
        
        Parameters:
            rsi_period (int): Period for RSI calculation (default: 14)
            oversold_level (float): RSI level considered oversold (default: 30)
            overbought_level (float): RSI level considered overbought (default: 70)
            position_size_pct (float): Position size as % of account (default: 0.95)
            stop_loss_pct (float): Stop loss percentage (default: 0.05)
            take_profit_pct (float): Take profit percentage (default: 0.10)
            rsi_smoothing (int): Additional smoothing periods (default: 1)
        """
        default_params = {
            'rsi_period': 14,
            'oversold_level': 30,
            'overbought_level': 70,
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.05,
            'take_profit_pct': 0.10,
            'rsi_smoothing': 1
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="RSIStrategy", parameters=default_params)
        
        # Strategy metadata
        self.description = f"RSI({self.parameters['rsi_period']}) {self.parameters['oversold_level']}/{self.parameters['overbought_level']}"
        self.version = "1.0"
        self.author = "AlgoTrading System"
        
        # Validate parameters
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate strategy parameters."""
        if self.parameters['rsi_period'] < 2:
            raise ValueError("RSI period must be at least 2")
        
        if not 0 < self.parameters['oversold_level'] < self.parameters['overbought_level'] < 100:
            raise ValueError("Invalid RSI levels: 0 < oversold < overbought < 100")
        
        if not 0 < self.parameters['position_size_pct'] <= 1:
            raise ValueError("Position size percentage must be between 0 and 1")
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # Apply smoothing if specified
        if self.parameters['rsi_smoothing'] > 1:
            rsi = rsi.rolling(window=self.parameters['rsi_smoothing']).mean()
        
        return rsi
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add RSI and related indicators to the data."""
        result_df = data.copy()
        
        # Calculate RSI
        rsi_period = self.parameters['rsi_period']
        result_df[f'RSI_{rsi_period}'] = self._calculate_rsi(result_df['Close'], rsi_period)
        
        # Add RSI levels
        result_df['RSI_Oversold'] = self.parameters['oversold_level']
        result_df['RSI_Overbought'] = self.parameters['overbought_level']
        
        # Calculate RSI momentum (rate of change)
        result_df['RSI_Momentum'] = result_df[f'RSI_{rsi_period}'].diff()
        
        # RSI divergence signals (basic implementation)
        result_df['Price_Higher_High'] = ((result_df['Close'] > result_df['Close'].shift(1)) & 
                                         (result_df['Close'].shift(1) > result_df['Close'].shift(2)))
        result_df['RSI_Lower_High'] = ((result_df[f'RSI_{rsi_period}'] < result_df[f'RSI_{rsi_period}'].shift(1)) & 
                                      (result_df[f'RSI_{rsi_period}'].shift(1) < result_df[f'RSI_{rsi_period}'].shift(2)))
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals based on RSI levels."""
        # Add technical indicators if not present
        rsi_col = f"RSI_{self.parameters['rsi_period']}"
        if rsi_col not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        # Ensure we have enough data
        min_periods = self.parameters['rsi_period'] + 1
        if len(result_df) < min_periods:
            self.logger.warning(f"Insufficient data for RSI strategy. Need at least {min_periods} periods.")
            return result_df
        
        oversold = self.parameters['oversold_level']
        overbought = self.parameters['overbought_level']
        
        # Generate signals
        for i in range(1, len(result_df)):
            current_rsi = result_df.iloc[i][rsi_col]
            prev_rsi = result_df.iloc[i-1][rsi_col]
            current_price = result_df.iloc[i]['Close']
            
            # Skip if RSI values are NaN
            if pd.isna(current_rsi) or pd.isna(prev_rsi):
                continue
            
            # BUY Signal: RSI crosses above oversold level
            if prev_rsi <= oversold and current_rsi > oversold:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                
                # Signal strength based on how oversold it was
                oversold_strength = max(0, (oversold - prev_rsi) / oversold)
                signal_strength = min(oversold_strength + 0.5, 1.0)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = signal_strength
                
                # Set entry, stop loss, and take profit
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 - self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
            
            # SELL Signal: RSI crosses below overbought level
            elif prev_rsi >= overbought and current_rsi < overbought:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                
                # Signal strength based on how overbought it was
                overbought_strength = max(0, (prev_rsi - overbought) / (100 - overbought))
                signal_strength = min(overbought_strength + 0.5, 1.0)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = signal_strength
                
                # Set entry, stop loss, and take profit for short
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 + self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 - self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
        
        self.logger.info(f"Generated {self.signals_generated} RSI signals")
        return result_df
    
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series, account_value: float) -> int:
        """Calculate position size based on RSI signal strength."""
        entry_price = signal_row.get('entry_price', signal_row.get('Close', 0))
        signal_strength = signal_row.get('signal_strength', 0.5)
        
        if entry_price <= 0:
            return 0
        
        # Adjust position size based on signal strength
        base_position_value = account_value * self.parameters['position_size_pct']
        adjusted_position_value = base_position_value * signal_strength
        position_size = int(adjusted_position_value / entry_price)
        
        # Ensure minimum position size
        if position_size == 0 and account_value >= entry_price:
            position_size = 1
        
        return position_size
    
    def entry_logic(self, signal_row: pd.Series, data: pd.DataFrame) -> bool:
        """Additional entry logic for RSI strategy."""
        rsi_col = f"RSI_{self.parameters['rsi_period']}"
        current_rsi = signal_row.get(rsi_col, 50)
        signal_strength = signal_row.get('signal_strength', 0)
        
        # Only enter with sufficient signal strength
        if signal_strength < 0.3:
            return False
        
        # Additional RSI validation
        signal = signal_row.get('signal', SignalType.HOLD.value)
        
        if signal == SignalType.BUY.value:
            # For buy signals, ensure RSI is not already too high
            if current_rsi > 50:  # RSI should still be in lower range
                return False
        
        elif signal == SignalType.SELL.value:
            # For sell signals, ensure RSI is not already too low
            if current_rsi < 50:  # RSI should still be in upper range
                return False
        
        return True
    
    def exit_logic(self, current_row: pd.Series, data: pd.DataFrame) -> bool:
        """RSI-based exit logic for open positions."""
        if not self.open_trades:
            return False
        
        rsi_col = f"RSI_{self.parameters['rsi_period']}"
        current_rsi = current_row.get(rsi_col, 50)
        
        if pd.isna(current_rsi):
            return False
        
        oversold = self.parameters['oversold_level']
        overbought = self.parameters['overbought_level']
        
        # Exit long positions if RSI becomes overbought
        if self.current_position == PositionType.LONG and current_rsi >= overbought:
            return True
        
        # Exit short positions if RSI becomes oversold
        if self.current_position == PositionType.SHORT and current_rsi <= oversold:
            return True
        
        return False


class RSIMeanReversionStrategy(BaseStrategy):
    """
    RSI Mean Reversion Strategy.
    
    More aggressive RSI strategy that trades extreme RSI levels.
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        """
        Initialize RSI Mean Reversion strategy.
        
        Parameters:
            rsi_period (int): Period for RSI calculation (default: 14)
            extreme_oversold (float): Extreme oversold level (default: 20)
            extreme_overbought (float): Extreme overbought level (default: 80)
            exit_rsi_level (float): RSI level to exit (default: 50)
            position_size_pct (float): Position size as % of account (default: 0.95)
        """
        default_params = {
            'rsi_period': 14,
            'extreme_oversold': 20,
            'extreme_overbought': 80,
            'exit_rsi_level': 50,
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.08,
            'take_profit_pct': 0.15
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="RSIMeanReversion", parameters=default_params)
        self.description = f"RSI Mean Reversion ({self.parameters['extreme_oversold']}/{self.parameters['extreme_overbought']})"
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add RSI to the data."""
        result_df = data.copy()
        rsi_period = self.parameters['rsi_period']
        result_df[f'RSI_{rsi_period}'] = self._calculate_rsi(result_df['Close'], rsi_period)
        
        # Add RSI levels
        result_df['RSI_Extreme_Oversold'] = self.parameters['extreme_oversold']
        result_df['RSI_Extreme_Overbought'] = self.parameters['extreme_overbought']
        result_df['RSI_Exit_Level'] = self.parameters['exit_rsi_level']
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate mean reversion signals based on extreme RSI levels."""
        rsi_col = f"RSI_{self.parameters['rsi_period']}"
        if rsi_col not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        extreme_oversold = self.parameters['extreme_oversold']
        extreme_overbought = self.parameters['extreme_overbought']
        
        # Generate signals
        for i in range(len(result_df)):
            current_rsi = result_df.iloc[i][rsi_col]
            current_price = result_df.iloc[i]['Close']
            
            if pd.isna(current_rsi):
                continue
            
            # BUY Signal: RSI is extremely oversold (mean reversion)
            if current_rsi <= extreme_oversold:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                
                # Higher signal strength for more extreme levels
                signal_strength = max(0.5, (extreme_oversold - current_rsi) / extreme_oversold + 0.5)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = min(signal_strength, 1.0)
                
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 - self.parameters['stop_loss_pct'])
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
            
            # SELL Signal: RSI is extremely overbought (mean reversion)
            elif current_rsi >= extreme_overbought:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                
                # Higher signal strength for more extreme levels
                signal_strength = max(0.5, (current_rsi - extreme_overbought) / (100 - extreme_overbought) + 0.5)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = min(signal_strength, 1.0)
                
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
    
    def exit_logic(self, current_row: pd.Series, data: pd.DataFrame) -> bool:
        """Exit when RSI returns to normal levels."""
        if not self.open_trades:
            return False
        
        rsi_col = f"RSI_{self.parameters['rsi_period']}"
        current_rsi = current_row.get(rsi_col, 50)
        exit_level = self.parameters['exit_rsi_level']
        
        if pd.isna(current_rsi):
            return False
        
        # Exit long positions when RSI reaches exit level from below
        if self.current_position == PositionType.LONG and current_rsi >= exit_level:
            return True
        
        # Exit short positions when RSI reaches exit level from above
        if self.current_position == PositionType.SHORT and current_rsi <= exit_level:
            return True
        
        return False


# Execution Steps:
# 1. Place this file in src/strategies/rsi_strategy.py
# 2. This provides two RSI-based strategies:
#    - RSIStrategy: Traditional RSI crossover strategy
#    - RSIMeanReversionStrategy: Aggressive mean reversion strategy
# 3. Usage example:
#    from src.strategies.rsi_strategy import RSIStrategy, RSIMeanReversionStrategy
#    
#    # Traditional RSI strategy
#    rsi_strategy = RSIStrategy({
#        'rsi_period': 14,
#        'oversold_level': 25,
#        'overbought_level': 75
#    })
#    
#    # Mean reversion strategy
#    mean_rev_strategy = RSIMeanReversionStrategy({
#        'extreme_oversold': 15,
#        'extreme_overbought': 85,
#        'exit_rsi_level': 50
#    })
# 4. Both strategies include RSI-specific entry/exit logic and position sizing
# 5. Ready for backtesting with proper risk management