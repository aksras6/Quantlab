"""Bollinger Bands trading strategies implementation."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from .base_strategy import BaseStrategy, SignalType, PositionType


class BollingerBandsStrategy(BaseStrategy):
    """
    Bollinger Bands Breakout Strategy.
    
    Generates BUY signals when price breaks above upper band,
    and SELL signals when price breaks below lower band.
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        """
        Initialize Bollinger Bands strategy.
        
        Parameters:
            bb_period (int): Period for Bollinger Bands calculation (default: 20)
            bb_std_dev (float): Standard deviation multiplier (default: 2.0)
            position_size_pct (float): Position size as % of account (default: 0.95)
            stop_loss_pct (float): Stop loss percentage (default: 0.05)
            take_profit_pct (float): Take profit percentage (default: 0.10)
            squeeze_threshold (float): BB squeeze detection threshold (default: 0.02)
        """
        default_params = {
            'bb_period': 20,
            'bb_std_dev': 2.0,
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.05,
            'take_profit_pct': 0.10,
            'squeeze_threshold': 0.02
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="BollingerBandsBreakout", parameters=default_params)
        
        # Strategy metadata
        self.description = f"BB({self.parameters['bb_period']}, {self.parameters['bb_std_dev']}) Breakout"
        self.version = "1.0"
        self.author = "AlgoTrading System"
        
        # Validate parameters
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate strategy parameters."""
        if self.parameters['bb_period'] < 2:
            raise ValueError("Bollinger Bands period must be at least 2")
        
        if self.parameters['bb_std_dev'] <= 0:
            raise ValueError("Standard deviation multiplier must be positive")
        
        if not 0 < self.parameters['position_size_pct'] <= 1:
            raise ValueError("Position size percentage must be between 0 and 1")
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, 
                                  std_dev: float = 2.0) -> tuple:
        """Calculate Bollinger Bands."""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add Bollinger Bands and related indicators to the data."""
        result_df = data.copy()
        
        bb_period = self.parameters['bb_period']
        bb_std_dev = self.parameters['bb_std_dev']
        
        # Calculate Bollinger Bands
        upper, middle, lower = self._calculate_bollinger_bands(
            result_df['Close'], bb_period, bb_std_dev
        )
        
        result_df[f'BB_Upper_{bb_period}'] = upper
        result_df[f'BB_Middle_{bb_period}'] = middle
        result_df[f'BB_Lower_{bb_period}'] = lower
        
        # Calculate additional BB indicators
        result_df['BB_Width'] = (upper - lower) / middle
        result_df['BB_Position'] = (result_df['Close'] - lower) / (upper - lower)
        
        # Bollinger Band squeeze detection
        bb_width_sma = result_df['BB_Width'].rolling(window=10).mean()
        result_df['BB_Squeeze'] = result_df['BB_Width'] < (bb_width_sma * self.parameters['squeeze_threshold'])
        
        # Price distance from bands
        result_df['Distance_Upper'] = (upper - result_df['Close']) / result_df['Close']
        result_df['Distance_Lower'] = (result_df['Close'] - lower) / result_df['Close']
        
        # Bollinger Band momentum
        result_df['BB_Momentum'] = result_df['BB_Position'].diff()
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals based on Bollinger Bands breakouts."""
        # Add technical indicators if not present
        bb_upper_col = f"BB_Upper_{self.parameters['bb_period']}"
        if bb_upper_col not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        bb_period = self.parameters['bb_period']
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        # Ensure we have enough data
        if len(result_df) < bb_period + 1:
            self.logger.warning(f"Insufficient data for BB strategy. Need at least {bb_period + 1} periods.")
            return result_df
        
        # Generate signals
        for i in range(1, len(result_df)):
            current_price = result_df.iloc[i]['Close']
            prev_price = result_df.iloc[i-1]['Close']
            
            current_upper = result_df.iloc[i][f'BB_Upper_{bb_period}']
            current_lower = result_df.iloc[i][f'BB_Lower_{bb_period}']
            prev_upper = result_df.iloc[i-1][f'BB_Upper_{bb_period}']
            prev_lower = result_df.iloc[i-1][f'BB_Lower_{bb_period}']
            
            # Skip if any BB values are NaN
            if any(pd.isna(val) for val in [current_upper, current_lower, prev_upper, prev_lower]):
                continue
            
            bb_position = result_df.iloc[i]['BB_Position']
            bb_width = result_df.iloc[i]['BB_Width']
            
            # BUY Signal: Price breaks above upper band
            if prev_price <= prev_upper and current_price > current_upper:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                
                # Signal strength based on breakout strength and BB width
                breakout_strength = (current_price - current_upper) / current_upper
                width_factor = min(bb_width * 10, 1.0)  # Wider bands = stronger signal
                signal_strength = min(breakout_strength * 20 + width_factor, 1.0)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = max(signal_strength, 0.5)
                
                # Set entry, stop loss, and take profit
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_lower  # Use lower band as stop
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
            
            # SELL Signal: Price breaks below lower band
            elif prev_price >= prev_lower and current_price < current_lower:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                
                # Signal strength based on breakout strength and BB width
                breakout_strength = (current_lower - current_price) / current_lower
                width_factor = min(bb_width * 10, 1.0)
                signal_strength = min(breakout_strength * 20 + width_factor, 1.0)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = max(signal_strength, 0.5)
                
                # Set entry, stop loss, and take profit for short
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_upper  # Use upper band as stop
                result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 - self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
        
        self.logger.info(f"Generated {self.signals_generated} Bollinger Bands signals")
        return result_df
    
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series, account_value: float) -> int:
        """Calculate position size based on BB signal strength and volatility."""
        entry_price = signal_row.get('entry_price', signal_row.get('Close', 0))
        signal_strength = signal_row.get('signal_strength', 0.5)
        bb_width = signal_row.get('BB_Width', 0.05)
        
        if entry_price <= 0:
            return 0
        
        # Adjust position size based on signal strength and volatility
        base_position_value = account_value * self.parameters['position_size_pct']
        
        # Reduce position size in high volatility (wide bands)
        volatility_adjustment = max(0.5, 1 - (bb_width * 5))
        
        adjusted_position_value = base_position_value * signal_strength * volatility_adjustment
        position_size = int(adjusted_position_value / entry_price)
        
        # Ensure minimum position size
        if position_size == 0 and account_value >= entry_price:
            position_size = 1
        
        return position_size
    
    def entry_logic(self, signal_row: pd.Series, data: pd.DataFrame) -> bool:
        """Additional entry logic for Bollinger Bands strategy."""
        signal_strength = signal_row.get('signal_strength', 0)
        bb_width = signal_row.get('BB_Width', 0)
        bb_squeeze = signal_row.get('BB_Squeeze', False)
        
        # Only enter with sufficient signal strength
        if signal_strength < 0.4:
            return False
        
        # Avoid entries during extreme squeezes (low volatility)
        if bb_squeeze and bb_width < 0.01:
            return False
        
        # Check if breakout is significant enough
        signal = signal_row.get('signal', SignalType.HOLD.value)
        current_price = signal_row.get('Close', 0)
        bb_period = self.parameters['bb_period']
        
        if signal == SignalType.BUY.value:
            upper_band = signal_row.get(f'BB_Upper_{bb_period}', 0)
            if upper_band > 0:
                breakout_percentage = (current_price - upper_band) / upper_band
                if breakout_percentage < 0.001:  # At least 0.1% breakout
                    return False
        
        elif signal == SignalType.SELL.value:
            lower_band = signal_row.get(f'BB_Lower_{bb_period}', 0)
            if lower_band > 0:
                breakout_percentage = (lower_band - current_price) / lower_band
                if breakout_percentage < 0.001:  # At least 0.1% breakout
                    return False
        
        return True
    
    def risk_management(self, data: pd.DataFrame, current_row: pd.Series) -> Optional[SignalType]:
        """BB-specific risk management."""
        base_risk_signal = super().risk_management(data, current_row)
        if base_risk_signal:
            return base_risk_signal
        
        if not self.open_trades:
            return None
        
        current_price = current_row.get('Close', 0)
        bb_period = self.parameters['bb_period']
        middle_band = current_row.get(f'BB_Middle_{bb_period}', 0)
        
        if current_price <= 0 or middle_band <= 0:
            return None
        
        # Exit if price returns to middle band (mean reversion)
        if self.current_position == PositionType.LONG and current_price <= middle_band:
            return SignalType.SELL
        
        if self.current_position == PositionType.SHORT and current_price >= middle_band:
            return SignalType.BUY
        
        return None


class BollingerBandsMeanReversionStrategy(BaseStrategy):
    """
    Bollinger Bands Mean Reversion Strategy.
    
    Opposite to breakout strategy - buys at lower band, sells at upper band.
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        """
        Initialize Bollinger Bands Mean Reversion strategy.
        
        Parameters:
            bb_period (int): Period for Bollinger Bands (default: 20)
            bb_std_dev (float): Standard deviation multiplier (default: 2.0)
            mean_reversion_threshold (float): How close to bands to trigger (default: 0.05)
            exit_middle_band (bool): Exit at middle band (default: True)
            position_size_pct (float): Position size as % of account (default: 0.95)
        """
        default_params = {
            'bb_period': 20,
            'bb_std_dev': 2.0,
            'mean_reversion_threshold': 0.05,
            'exit_middle_band': True,
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.08,
            'take_profit_pct': 0.12
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="BollingerBandsMeanReversion", parameters=default_params)
        self.description = f"BB({self.parameters['bb_period']}, {self.parameters['bb_std_dev']}) Mean Reversion"
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, 
                                  std_dev: float = 2.0) -> tuple:
        """Calculate Bollinger Bands."""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add Bollinger Bands for mean reversion."""
        result_df = data.copy()
        
        bb_period = self.parameters['bb_period']
        bb_std_dev = self.parameters['bb_std_dev']
        
        # Calculate Bollinger Bands
        upper, middle, lower = self._calculate_bollinger_bands(
            result_df['Close'], bb_period, bb_std_dev
        )
        
        result_df[f'BB_Upper_{bb_period}'] = upper
        result_df[f'BB_Middle_{bb_period}'] = middle
        result_df[f'BB_Lower_{bb_period}'] = lower
        
        # Calculate BB position (0 = at lower band, 1 = at upper band)
        result_df['BB_Position'] = (result_df['Close'] - lower) / (upper - lower)
        
        # Distance from bands as percentage
        result_df['Distance_Upper_Pct'] = (upper - result_df['Close']) / result_df['Close']
        result_df['Distance_Lower_Pct'] = (result_df['Close'] - lower) / result_df['Close']
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate mean reversion signals based on proximity to BB bands."""
        bb_upper_col = f"BB_Upper_{self.parameters['bb_period']}"
        if bb_upper_col not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        bb_period = self.parameters['bb_period']
        threshold = self.parameters['mean_reversion_threshold']
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        # Generate signals
        for i in range(len(result_df)):
            current_price = result_df.iloc[i]['Close']
            upper_band = result_df.iloc[i][f'BB_Upper_{bb_period}']
            lower_band = result_df.iloc[i][f'BB_Lower_{bb_period}']
            middle_band = result_df.iloc[i][f'BB_Middle_{bb_period}']
            
            if any(pd.isna(val) for val in [upper_band, lower_band, middle_band]):
                continue
            
            distance_upper_pct = result_df.iloc[i]['Distance_Upper_Pct']
            distance_lower_pct = result_df.iloc[i]['Distance_Lower_Pct']
            
            # BUY Signal: Price is close to lower band (mean reversion up)
            if distance_lower_pct <= threshold:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                
                # Signal strength based on proximity to lower band
                signal_strength = max(0.5, (threshold - distance_lower_pct) / threshold + 0.5)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = min(signal_strength, 1.0)
                
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = lower_band * 0.98  # Below lower band
                
                # Take profit at middle band or upper band
                if self.parameters['exit_middle_band']:
                    result_df.iloc[i, result_df.columns.get_loc('take_profit')] = middle_band
                else:
                    result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
            
            # SELL Signal: Price is close to upper band (mean reversion down)
            elif distance_upper_pct <= threshold:
                result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                
                # Signal strength based on proximity to upper band
                signal_strength = max(0.5, (threshold - distance_upper_pct) / threshold + 0.5)
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = min(signal_strength, 1.0)
                
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = upper_band * 1.02  # Above upper band
                
                # Take profit at middle band or target
                if self.parameters['exit_middle_band']:
                    result_df.iloc[i, result_df.columns.get_loc('take_profit')] = middle_band
                else:
                    result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 - self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
        
        return result_df
    
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series, account_value: float) -> int:
        """Calculate position size for mean reversion strategy."""
        entry_price = signal_row.get('entry_price', signal_row.get('Close', 0))
        signal_strength = signal_row.get('signal_strength', 0.5)
        
        if entry_price <= 0:
            return 0
        
        # Use signal strength to adjust position size
        base_position_value = account_value * self.parameters['position_size_pct']
        adjusted_position_value = base_position_value * signal_strength
        position_size = int(adjusted_position_value / entry_price)
        
        if position_size == 0 and account_value >= entry_price:
            position_size = 1
        
        return position_size
    
    def exit_logic(self, current_row: pd.Series, data: pd.DataFrame) -> bool:
        """Exit logic for mean reversion strategy."""
        if not self.open_trades or not self.parameters['exit_middle_band']:
            return False
        
        bb_period = self.parameters['bb_period']
        current_price = current_row.get('Close', 0)
        middle_band = current_row.get(f'BB_Middle_{bb_period}', 0)
        
        if current_price <= 0 or middle_band <= 0:
            return False
        
        # Exit long positions when price reaches middle band
        if self.current_position == PositionType.LONG and current_price >= middle_band:
            return True
        
        # Exit short positions when price reaches middle band
        if self.current_position == PositionType.SHORT and current_price <= middle_band:
            return True
        
        return False


class BollingerBandsSqueezeStrategy(BaseStrategy):
    """
    Bollinger Bands Squeeze Strategy.
    
    Trades the expansion after a squeeze (low volatility period).
    """
    
    def __init__(self, parameters: Dict[str, Any] = None):
        """
        Initialize BB Squeeze strategy.
        
        Parameters:
            bb_period (int): Period for Bollinger Bands (default: 20)
            bb_std_dev (float): Standard deviation multiplier (default: 2.0)
            squeeze_periods (int): Periods to detect squeeze (default: 10)
            squeeze_threshold (float): BB width threshold for squeeze (default: 0.02)
            expansion_threshold (float): Width increase for expansion (default: 1.5)
            momentum_period (int): Period for momentum calculation (default: 5)
        """
        default_params = {
            'bb_period': 20,
            'bb_std_dev': 2.0,
            'squeeze_periods': 10,
            'squeeze_threshold': 0.02,
            'expansion_threshold': 1.5,
            'momentum_period': 5,
            'position_size_pct': 0.95,
            'stop_loss_pct': 0.06,
            'take_profit_pct': 0.15
        }
        
        if parameters:
            default_params.update(parameters)
        
        super().__init__(name="BollingerBandsSqueeze", parameters=default_params)
        self.description = f"BB Squeeze ({self.parameters['bb_period']}, {self.parameters['squeeze_periods']})"
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, 
                                  std_dev: float = 2.0) -> tuple:
        """Calculate Bollinger Bands."""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add BB squeeze indicators."""
        result_df = data.copy()
        
        bb_period = self.parameters['bb_period']
        bb_std_dev = self.parameters['bb_std_dev']
        squeeze_periods = self.parameters['squeeze_periods']
        
        # Calculate Bollinger Bands
        upper, middle, lower = self._calculate_bollinger_bands(
            result_df['Close'], bb_period, bb_std_dev
        )
        
        result_df[f'BB_Upper_{bb_period}'] = upper
        result_df[f'BB_Middle_{bb_period}'] = middle
        result_df[f'BB_Lower_{bb_period}'] = lower
        
        # Calculate BB width and squeeze detection
        result_df['BB_Width'] = (upper - lower) / middle
        bb_width_sma = result_df['BB_Width'].rolling(window=squeeze_periods).mean()
        result_df['BB_Width_SMA'] = bb_width_sma
        
        # Squeeze detection
        result_df['BB_Squeeze'] = result_df['BB_Width'] < self.parameters['squeeze_threshold']
        result_df['Squeeze_Count'] = result_df['BB_Squeeze'].rolling(window=squeeze_periods).sum()
        
        # Expansion detection
        result_df['BB_Width_Change'] = result_df['BB_Width'] / result_df['BB_Width'].shift(1)
        result_df['BB_Expansion'] = result_df['BB_Width_Change'] > self.parameters['expansion_threshold']
        
        # Momentum calculation
        momentum_period = self.parameters['momentum_period']
        result_df['Price_Momentum'] = result_df['Close'].pct_change(momentum_period)
        
        return result_df
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on squeeze and expansion."""
        if 'BB_Squeeze' not in data.columns:
            data = self.add_technical_indicators(data)
        
        result_df = data.copy()
        squeeze_periods = self.parameters['squeeze_periods']
        
        # Initialize signal columns
        result_df['signal'] = SignalType.HOLD.value
        result_df['signal_strength'] = 0.0
        result_df['entry_price'] = np.nan
        result_df['stop_loss'] = np.nan
        result_df['take_profit'] = np.nan
        
        # Generate signals
        for i in range(squeeze_periods, len(result_df)):
            squeeze_count = result_df.iloc[i]['Squeeze_Count']
            bb_expansion = result_df.iloc[i]['BB_Expansion']
            price_momentum = result_df.iloc[i]['Price_Momentum']
            current_price = result_df.iloc[i]['Close']
            
            # Signal conditions: Recent squeeze + expansion + momentum
            if squeeze_count >= squeeze_periods * 0.7 and bb_expansion and abs(price_momentum) > 0.02:
                
                # Direction based on momentum
                if price_momentum > 0:
                    result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.BUY.value
                else:
                    result_df.iloc[i, result_df.columns.get_loc('signal')] = SignalType.SELL.value
                
                # Signal strength based on momentum and squeeze duration
                momentum_strength = min(abs(price_momentum) * 10, 1.0)
                squeeze_strength = min(squeeze_count / squeeze_periods, 1.0)
                signal_strength = (momentum_strength + squeeze_strength) / 2
                
                result_df.iloc[i, result_df.columns.get_loc('signal_strength')] = signal_strength
                result_df.iloc[i, result_df.columns.get_loc('entry_price')] = current_price
                
                if price_momentum > 0:  # BUY
                    result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 - self.parameters['stop_loss_pct'])
                    result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 + self.parameters['take_profit_pct'])
                else:  # SELL
                    result_df.iloc[i, result_df.columns.get_loc('stop_loss')] = current_price * (1 + self.parameters['stop_loss_pct'])
                    result_df.iloc[i, result_df.columns.get_loc('take_profit')] = current_price * (1 - self.parameters['take_profit_pct'])
                
                self.signals_generated += 1
        
        return result_df
    
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series, account_value: float) -> int:
        """Calculate position size for squeeze strategy."""
        entry_price = signal_row.get('entry_price', signal_row.get('Close', 0))
        signal_strength = signal_row.get('signal_strength', 0.5)
        
        if entry_price <= 0:
            return 0
        
        # Higher position size for stronger signals after longer squeezes
        base_position_value = account_value * self.parameters['position_size_pct']
        adjusted_position_value = base_position_value * signal_strength
        position_size = int(adjusted_position_value / entry_price)
        
        if position_size == 0 and account_value >= entry_price:
            position_size = 1
        
        return position_size


# Execution Steps:
# 1. Place this file in src/strategies/bollinger_bands.py
# 2. This provides three BB-based strategies:
#    - BollingerBandsStrategy: Breakout strategy
#    - BollingerBandsMeanReversionStrategy: Mean reversion strategy  
#    - BollingerBandsSqueezeStrategy: Squeeze/expansion strategy
# 3. Usage example:
#    from src.strategies.bollinger_bands import BollingerBandsStrategy
#    
#    bb_strategy = BollingerBandsStrategy({
#        'bb_period': 20,
#        'bb_std_dev': 2.5,
#        'position_size_pct': 0.9
#    })
#    
#    signals = bb_strategy.generate_signals(data)
# 4. Each strategy has unique entry/exit logic suited to different market conditions
# 5. Ready for backtesting with comprehensive BB analysis