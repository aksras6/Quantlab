# src/strategies/__init__.py
"""Trading strategies package for the algorithmic trading system."""

from .base_strategy import BaseStrategy, SignalType, PositionType, Trade
from .moving_average import MovingAverageCrossoverStrategy, SimpleMovingAverageStrategy
from .rsi_strategy import RSIStrategy, RSIMeanReversionStrategy
from .bollinger_bands import (BollingerBandsStrategy, BollingerBandsMeanReversionStrategy, 
                             BollingerBandsSqueezeStrategy)
from .strategy_registry import (StrategyRegistry, strategy_registry, 
                               create_strategy, list_strategies, get_strategy_info,
                               search_strategies, get_strategies_by_type)

__all__ = [
    # Base classes
    'BaseStrategy', 'SignalType', 'PositionType', 'Trade',
    
    # Moving Average strategies
    'MovingAverageCrossoverStrategy', 'SimpleMovingAverageStrategy',
    
    # RSI strategies
    'RSIStrategy', 'RSIMeanReversionStrategy',
    
    # Bollinger Bands strategies
    'BollingerBandsStrategy', 'BollingerBandsMeanReversionStrategy', 'BollingerBandsSqueezeStrategy',
    
    # Registry
    'StrategyRegistry', 'strategy_registry',
    'create_strategy', 'list_strategies', 'get_strategy_info',
    'search_strategies', 'get_strategies_by_type'
]