"""Base strategy class that all trading strategies must inherit from."""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple, Any
from enum import Enum
from datetime import datetime
import logging


class SignalType(Enum):
    """Trading signal types."""
    BUY = 1
    SELL = -1
    HOLD = 0


class PositionType(Enum):
    """Position types."""
    LONG = 1
    SHORT = -1
    FLAT = 0


class OrderType(Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class Trade:
    """Represents a single trade."""
    
    def __init__(self, ticker: str, entry_date: datetime, entry_price: float,
                 quantity: int, position_type: PositionType, strategy_name: str):
        self.ticker = ticker
        self.entry_date = entry_date
        self.entry_price = entry_price
        self.quantity = abs(quantity)  # Always positive
        self.position_type = position_type
        self.strategy_name = strategy_name
        
        # Exit details (filled when trade is closed)
        self.exit_date: Optional[datetime] = None
        self.exit_price: Optional[float] = None
        self.exit_reason: Optional[str] = None
        
        # Trade metrics
        self.pnl: Optional[float] = None
        self.pnl_pct: Optional[float] = None
        self.hold_days: Optional[int] = None
        self.is_open: bool = True
    
    def close_trade(self, exit_date: datetime, exit_price: float, exit_reason: str = "Signal"):
        """Close the trade and calculate metrics."""
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.exit_reason = exit_reason
        self.is_open = False
        
        # Calculate P&L
        if self.position_type == PositionType.LONG:
            self.pnl = (exit_price - self.entry_price) * self.quantity
        else:  # SHORT
            self.pnl = (self.entry_price - exit_price) * self.quantity
        
        self.pnl_pct = (self.pnl / (self.entry_price * self.quantity)) * 100
        
        # Calculate holding period
        self.hold_days = (exit_date - self.entry_date).days
    
    def unrealized_pnl(self, current_price: float) -> float:
        """Calculate unrealized P&L for open trades."""
        if not self.is_open:
            return self.pnl or 0.0
        
        if self.position_type == PositionType.LONG:
            return (current_price - self.entry_price) * self.quantity
        else:  # SHORT
            return (self.entry_price - current_price) * self.quantity
    
    def to_dict(self) -> Dict:
        """Convert trade to dictionary."""
        return {
            'ticker': self.ticker,
            'strategy': self.strategy_name,
            'entry_date': self.entry_date,
            'entry_price': self.entry_price,
            'exit_date': self.exit_date,
            'exit_price': self.exit_price,
            'quantity': self.quantity,
            'position_type': self.position_type.name,
            'exit_reason': self.exit_reason,
            'pnl': self.pnl,
            'pnl_pct': self.pnl_pct,
            'hold_days': self.hold_days,
            'is_open': self.is_open
        }


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    All strategies must inherit from this class and implement the required methods.
    This ensures consistency across all strategies and enables the backtesting framework.
    """
    
    def __init__(self, name: str, parameters: Dict[str, Any] = None):
        """
        Initialize the strategy.
        
        Args:
            name: Strategy name
            parameters: Strategy-specific parameters
        """
        self.name = name
        self.parameters = parameters or {}
        self.logger = logging.getLogger(f"{__name__}.{name}")
        
        # Trading state
        self.current_position = PositionType.FLAT
        self.position_size = 0
        self.open_trades: List[Trade] = []
        self.closed_trades: List[Trade] = []
        
        # Strategy metadata
        self.description = ""
        self.version = "1.0"
        self.author = ""
        
        # Performance tracking
        self.signals_generated = 0
        self.trades_executed = 0
        
        self.logger.info(f"Strategy {self.name} initialized with parameters: {self.parameters}")
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals based on the data.
        
        Args:
            data: DataFrame with OHLCV data and any technical indicators
            
        Returns:
            DataFrame with additional columns:
            - 'signal': SignalType (BUY=1, SELL=-1, HOLD=0)
            - 'signal_strength': Float between 0-1 indicating confidence
            - 'entry_price': Suggested entry price (optional)
            - 'stop_loss': Suggested stop loss price (optional)
            - 'take_profit': Suggested take profit price (optional)
        """
        pass
    
    @abstractmethod
    def calculate_position_size(self, data: pd.DataFrame, signal_row: pd.Series,
                              account_value: float) -> int:
        """
        Calculate position size for a trade.
        
        Args:
            data: Historical data DataFrame
            signal_row: Current row with signal information
            account_value: Current account value
            
        Returns:
            Position size (number of shares/contracts)
        """
        pass
    
    def validate_signal(self, signal_row: pd.Series, data: pd.DataFrame) -> bool:
        """
        Validate if a signal should be acted upon.
        
        Args:
            signal_row: Row containing the signal
            data: Full data DataFrame for context
            
        Returns:
            True if signal is valid, False otherwise
        """
        # Default validation - can be overridden by child strategies
        signal = signal_row.get('signal', SignalType.HOLD)
        
        # Don't generate duplicate signals
        if signal == SignalType.BUY and self.current_position == PositionType.LONG:
            return False
        if signal == SignalType.SELL and self.current_position == PositionType.SHORT:
            return False
        
        # Basic price validation
        if 'Close' in signal_row and signal_row['Close'] <= 0:
            return False
        
        return signal != SignalType.HOLD
    
    def risk_management(self, data: pd.DataFrame, current_row: pd.Series) -> Optional[SignalType]:
        """
        Apply risk management rules.
        
        Args:
            data: Historical data
            current_row: Current data row
            
        Returns:
            Risk management signal (e.g., stop loss trigger) or None
        """
        if not self.open_trades:
            return None
        
        current_price = current_row.get('Close', 0)
        if current_price <= 0:
            return None
        
        # Check stop losses for open trades
        for trade in self.open_trades:
            # Simple stop loss logic (can be enhanced by child strategies)
            if hasattr(current_row, 'stop_loss') and current_row.get('stop_loss'):
                stop_price = current_row['stop_loss']
                
                if trade.position_type == PositionType.LONG and current_price <= stop_price:
                    return SignalType.SELL
                elif trade.position_type == PositionType.SHORT and current_price >= stop_price:
                    return SignalType.BUY
        
        return None
    
    def entry_logic(self, signal_row: pd.Series, data: pd.DataFrame) -> bool:
        """
        Additional entry logic beyond basic signal generation.
        
        Args:
            signal_row: Row with signal
            data: Full data for context
            
        Returns:
            True if entry should be taken
        """
        return True  # Default: take all valid signals
    
    def exit_logic(self, current_row: pd.Series, data: pd.DataFrame) -> bool:
        """
        Additional exit logic for open positions.
        
        Args:
            current_row: Current data row
            data: Full data for context
            
        Returns:
            True if position should be closed
        """
        return False  # Default: only exit on signals
    
    def update_position(self, trade: Trade):
        """Update position tracking when a trade is opened."""
        self.open_trades.append(trade)
        
        if trade.position_type == PositionType.LONG:
            self.position_size += trade.quantity
            self.current_position = PositionType.LONG
        else:
            self.position_size -= trade.quantity
            self.current_position = PositionType.SHORT
        
        self.trades_executed += 1
    
    def close_position(self, exit_date: datetime, exit_price: float, exit_reason: str = "Signal"):
        """Close all open positions."""
        for trade in self.open_trades[:]:  # Use slice to avoid modification during iteration
            trade.close_trade(exit_date, exit_price, exit_reason)
            self.closed_trades.append(trade)
            self.open_trades.remove(trade)
        
        self.current_position = PositionType.FLAT
        self.position_size = 0
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Get strategy information and statistics."""
        return {
            'name': self.name,
            'description': self.description,
            'version': self.version,
            'author': self.author,
            'parameters': self.parameters,
            'signals_generated': self.signals_generated,
            'trades_executed': self.trades_executed,
            'open_trades': len(self.open_trades),
            'closed_trades': len(self.closed_trades),
            'current_position': self.current_position.name,
            'position_size': self.position_size
        }
    
    def get_trades_dataframe(self) -> pd.DataFrame:
        """Get all trades as a DataFrame."""
        all_trades = self.closed_trades + self.open_trades
        if not all_trades:
            return pd.DataFrame()
        
        return pd.DataFrame([trade.to_dict() for trade in all_trades])
    
    def reset(self):
        """Reset strategy state for new backtest."""
        self.current_position = PositionType.FLAT
        self.position_size = 0
        self.open_trades.clear()
        self.closed_trades.clear()
        self.signals_generated = 0
        self.trades_executed = 0
        self.logger.info(f"Strategy {self.name} reset")
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add strategy-specific technical indicators to the data.
        Override this method to add custom indicators.
        
        Args:
            data: OHLCV data
            
        Returns:
            Data with additional technical indicators
        """
        return data  # Default: no additional indicators
    
    def __str__(self) -> str:
        return f"Strategy(name={self.name}, parameters={self.parameters})"
    
    def __repr__(self) -> str:
        return self.__str__()


# Execution Steps:
# 1. This is the foundation that ALL trading strategies must inherit from
# 2. Place this file in src/strategies/base_strategy.py
# 3. Key features provided:
#    - Standardized signal generation interface
#    - Position and trade tracking
#    - Risk management framework
#    - Validation and entry/exit logic hooks
#    - Performance tracking
# 4. Next, we'll create concrete strategy examples that inherit from this base
# 5. The backtesting engine will use this interface to run any strategy consistently