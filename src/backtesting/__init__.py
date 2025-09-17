# src/backtesting/__init__.py
"""Backtesting package for the algorithmic trading system."""

from .engine import BacktestingEngine, BacktestConfig
from .metrics import PerformanceMetrics

__all__ = [
    'BacktestingEngine', 
    'BacktestConfig', 
    'PerformanceMetrics'
]