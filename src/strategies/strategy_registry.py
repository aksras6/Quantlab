"""Strategy registry for managing and discovering trading strategies."""

import importlib
import inspect
from typing import Dict, List, Type, Any, Optional
from pathlib import Path
import logging

from .base_strategy import BaseStrategy
from ..utils.helpers import print_success, print_warning, print_error, print_info


class StrategyRegistry:
    """
    Registry for managing trading strategies.
    
    Provides functionality to:
    - Register strategies automatically
    - Create strategy instances with parameters
    - List available strategies
    - Validate strategy implementations
    """
    
    def __init__(self):
        """Initialize the strategy registry."""
        self.logger = logging.getLogger(__name__)
        self._strategies: Dict[str, Type[BaseStrategy]] = {}
        self._strategy_metadata: Dict[str, Dict[str, Any]] = {}
        
        # Auto-register built-in strategies
        self._auto_register_strategies()
    
    def _auto_register_strategies(self):
        """Automatically register all built-in strategies."""
        try:
            # Import and register moving average strategies
            from .moving_average import MovingAverageCrossoverStrategy, SimpleMovingAverageStrategy
            self.register_strategy(MovingAverageCrossoverStrategy)
            self.register_strategy(SimpleMovingAverageStrategy)
            
            # Import and register RSI strategies
            from .rsi_strategy import RSIStrategy, RSIMeanReversionStrategy
            self.register_strategy(RSIStrategy)
            self.register_strategy(RSIMeanReversionStrategy)
            
            # Import and register Bollinger Bands strategies
            from .bollinger_bands import (BollingerBandsStrategy, BollingerBandsMeanReversionStrategy, 
                                        BollingerBandsSqueezeStrategy)
            self.register_strategy(BollingerBandsStrategy)
            self.register_strategy(BollingerBandsMeanReversionStrategy)
            self.register_strategy(BollingerBandsSqueezeStrategy)
            
            print_success(f"Auto-registered {len(self._strategies)} built-in strategies")
            
        except ImportError as e:
            print_warning(f"Could not import some strategies: {e}")
        except Exception as e:
            print_error(f"Error during auto-registration: {e}")
    
    def register_strategy(self, strategy_class: Type[BaseStrategy]) -> bool:
        """
        Register a strategy class.
        
        Args:
            strategy_class: Strategy class that inherits from BaseStrategy
            
        Returns:
            True if registration successful, False otherwise
        """
        try:
            # Validate strategy class
            if not self._validate_strategy_class(strategy_class):
                return False
            
            # Create a dummy instance to get metadata
            try:
                dummy_instance = strategy_class()
                strategy_name = dummy_instance.name
            except Exception as e:
                self.logger.error(f"Could not create instance of {strategy_class.__name__}: {e}")
                return False
            
            # Register the strategy
            self._strategies[strategy_name] = strategy_class
            
            # Store metadata
            self._strategy_metadata[strategy_name] = {
                'class_name': strategy_class.__name__,
                'module': strategy_class.__module__,
                'description': getattr(dummy_instance, 'description', ''),
                'version': getattr(dummy_instance, 'version', '1.0'),
                'author': getattr(dummy_instance, 'author', ''),
                'parameters': getattr(dummy_instance, 'parameters', {}),
                'default_parameters': dummy_instance.parameters.copy()
            }
            
            self.logger.info(f"Registered strategy: {strategy_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to register strategy {strategy_class.__name__}: {e}")
            return False
    
    def _validate_strategy_class(self, strategy_class: Type[BaseStrategy]) -> bool:
        """Validate that a class is a proper strategy implementation."""
        # Check if it's a class
        if not inspect.isclass(strategy_class):
            self.logger.error(f"{strategy_class} is not a class")
            return False
        
        # Check if it inherits from BaseStrategy
        if not issubclass(strategy_class, BaseStrategy):
            self.logger.error(f"{strategy_class.__name__} does not inherit from BaseStrategy")
            return False
        
        # Check if it's not the abstract base class itself
        if strategy_class is BaseStrategy:
            self.logger.error("Cannot register the abstract BaseStrategy class")
            return False
        
        # Check if required methods are implemented
        required_methods = ['generate_signals', 'calculate_position_size']
        for method_name in required_methods:
            if not hasattr(strategy_class, method_name):
                self.logger.error(f"{strategy_class.__name__} missing required method: {method_name}")
                return False
            
            method = getattr(strategy_class, method_name)
            if getattr(method, '__isabstractmethod__', False):
                self.logger.error(f"{strategy_class.__name__}.{method_name} is not implemented")
                return False
        
        return True
    
    def create_strategy(self, strategy_name: str, parameters: Optional[Dict[str, Any]] = None) -> Optional[BaseStrategy]:
        """
        Create an instance of a registered strategy.
        
        Args:
            strategy_name: Name of the strategy to create
            parameters: Strategy parameters (optional)
            
        Returns:
            Strategy instance or None if creation failed
        """
        if strategy_name not in self._strategies:
            self.logger.error(f"Strategy '{strategy_name}' not found in registry")
            available = list(self._strategies.keys())
            print_error(f"Strategy '{strategy_name}' not found. Available: {available}")
            return None
        
        try:
            strategy_class = self._strategies[strategy_name]
            
            if parameters:
                strategy = strategy_class(parameters=parameters)
            else:
                strategy = strategy_class()
            
            self.logger.info(f"Created strategy instance: {strategy_name}")
            return strategy
            
        except Exception as e:
            self.logger.error(f"Failed to create strategy '{strategy_name}': {e}")
            print_error(f"Failed to create strategy '{strategy_name}': {e}")
            return None
    
    def list_strategies(self) -> List[str]:
        """Get list of all registered strategy names."""
        return list(self._strategies.keys())
    
    def get_strategy_info(self, strategy_name: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a strategy.
        
        Args:
            strategy_name: Name of the strategy
            
        Returns:
            Dictionary with strategy information or None if not found
        """
        if strategy_name not in self._strategy_metadata:
            return None
        
        return self._strategy_metadata[strategy_name].copy()
    
    def get_all_strategies_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all registered strategies."""
        return {name: info.copy() for name, info in self._strategy_metadata.items()}
    
    def search_strategies(self, keyword: str) -> List[str]:
        """
        Search for strategies by keyword in name or description.
        
        Args:
            keyword: Search keyword
            
        Returns:
            List of matching strategy names
        """
        keyword_lower = keyword.lower()
        matches = []
        
        for name, metadata in self._strategy_metadata.items():
            # Search in name
            if keyword_lower in name.lower():
                matches.append(name)
                continue
            
            # Search in description
            description = metadata.get('description', '').lower()
            if keyword_lower in description:
                matches.append(name)
                continue
            
            # Search in class name
            class_name = metadata.get('class_name', '').lower()
            if keyword_lower in class_name:
                matches.append(name)
        
        return matches
    
    def get_strategies_by_type(self, strategy_type: str) -> List[str]:
        """
        Get strategies by type (based on name patterns).
        
        Args:
            strategy_type: Type keyword (e.g., 'moving_average', 'rsi', 'bollinger')
            
        Returns:
            List of matching strategy names
        """
        type_lower = strategy_type.lower()
        matches = []
        
        type_keywords = {
            'moving_average': ['moving', 'ma', 'average'],
            'rsi': ['rsi'],
            'bollinger': ['bollinger', 'bb'],
            'momentum': ['momentum', 'rsi', 'macd'],
            'mean_reversion': ['mean', 'reversion'],
            'breakout': ['breakout', 'break'],
            'trend': ['trend', 'moving', 'ma']
        }
        
        keywords = type_keywords.get(type_lower, [type_lower])
        
        for name in self._strategies.keys():
            name_lower = name.lower()
            if any(keyword in name_lower for keyword in keywords):
                matches.append(name)
        
        return matches
    
    def validate_strategy_parameters(self, strategy_name: str, parameters: Dict[str, Any]) -> tuple:
        """
        Validate strategy parameters.
        
        Args:
            strategy_name: Name of the strategy
            parameters: Parameters to validate
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        if strategy_name not in self._strategies:
            return False, [f"Strategy '{strategy_name}' not found"]
        
        try:
            # Try to create strategy with parameters
            strategy = self.create_strategy(strategy_name, parameters)
            if strategy is None:
                return False, ["Failed to create strategy with given parameters"]
            
            return True, []
        except Exception as e:
            return False, [str(e)]
            
    def get_parameter_recommendations(self, strategy_name: str) -> Optional[Dict[str, Any]]:
        """
        Get parameter recommendations for a strategy.
        
        Args:
            strategy_name: Name of the strategy
            
        Returns:
            Dictionary with parameter recommendations or None if not found
        """
        if strategy_name not in self._strategy_metadata:
            return None
        
        metadata = self._strategy_metadata[strategy_name]
        default_params = metadata.get('default_parameters', {})
        
        # Add parameter recommendations based on strategy type
        recommendations = {
            'default': default_params.copy(),
            'conservative': {},
            'aggressive': {},
            'description': {}
        }
        
        # Strategy-specific recommendations
        if 'MovingAverage' in strategy_name:
            recommendations['conservative'] = {**default_params, 'position_size_pct': 0.5, 'stop_loss_pct': 0.03}
            recommendations['aggressive'] = {**default_params, 'position_size_pct': 0.95, 'stop_loss_pct': 0.08}
            recommendations['description'] = {
                'fast_period': 'Periods for fast moving average (lower = more sensitive)',
                'slow_period': 'Periods for slow moving average (higher = more stable)',
                'ma_type': 'Type of moving average: SMA (simple) or EMA (exponential)',
                'position_size_pct': 'Percentage of account to risk per trade (0-1)',
                'stop_loss_pct': 'Stop loss as percentage of entry price'
            }
        
        elif 'RSI' in strategy_name:
            recommendations['conservative'] = {**default_params, 'oversold_level': 25, 'overbought_level': 75, 'position_size_pct': 0.6}
            recommendations['aggressive'] = {**default_params, 'oversold_level': 35, 'overbought_level': 65, 'position_size_pct': 0.9}
            recommendations['description'] = {
                'rsi_period': 'Periods for RSI calculation (14 is standard)',
                'oversold_level': 'RSI level considered oversold (lower = more extreme)',
                'overbought_level': 'RSI level considered overbought (higher = more extreme)',
                'position_size_pct': 'Percentage of account to risk per trade'
            }
        
        elif 'Bollinger' in strategy_name:
            recommendations['conservative'] = {**default_params, 'bb_std_dev': 2.5, 'position_size_pct': 0.6}
            recommendations['aggressive'] = {**default_params, 'bb_std_dev': 1.5, 'position_size_pct': 0.9}
            recommendations['description'] = {
                'bb_period': 'Periods for Bollinger Bands calculation (20 is standard)',
                'bb_std_dev': 'Standard deviation multiplier (higher = wider bands)',
                'position_size_pct': 'Percentage of account to risk per trade'
            }
        
        return recommendations
    
    def compare_strategies(self, strategy_names: List[str]) -> Dict[str, Any]:
        """
        Compare multiple strategies.
        
        Args:
            strategy_names: List of strategy names to compare
            
        Returns:
            Dictionary with comparison information
        """
        comparison = {
            'strategies': {},
            'common_parameters': [],
            'unique_features': {}
        }
        
        all_parameters = set()
        
        for name in strategy_names:
            if name in self._strategy_metadata:
                metadata = self._strategy_metadata[name]
                comparison['strategies'][name] = {
                    'description': metadata.get('description', ''),
                    'parameters': list(metadata.get('default_parameters', {}).keys()),
                    'class_name': metadata.get('class_name', ''),
                    'version': metadata.get('version', '')
                }
                all_parameters.update(metadata.get('default_parameters', {}).keys())
        
        # Find common parameters
        if comparison['strategies']:
            param_counts = {}
            for strategy_info in comparison['strategies'].values():
                for param in strategy_info['parameters']:
                    param_counts[param] = param_counts.get(param, 0) + 1
            
            num_strategies = len(comparison['strategies'])
            comparison['common_parameters'] = [
                param for param, count in param_counts.items() 
                if count == num_strategies
            ]
        
        return comparison
    
    def export_strategy_catalog(self) -> Dict[str, Any]:
        """
        Export complete strategy catalog for documentation.
        
        Returns:
            Complete catalog of all strategies with detailed information
        """
        catalog = {
            'total_strategies': len(self._strategies),
            'categories': {},
            'strategies': {}
        }
        
        # Categorize strategies
        categories = {
            'Trend Following': [],
            'Mean Reversion': [],
            'Momentum': [],
            'Volatility': [],
            'Other': []
        }
        
        for name, metadata in self._strategy_metadata.items():
            description = metadata.get('description', '').lower()
            class_name = metadata.get('class_name', '').lower()
            
            # Categorize based on keywords
            if any(keyword in description or keyword in class_name 
                   for keyword in ['moving', 'trend', 'ma', 'crossover']):
                categories['Trend Following'].append(name)
            elif any(keyword in description or keyword in class_name 
                     for keyword in ['mean', 'reversion', 'bounce']):
                categories['Mean Reversion'].append(name)
            elif any(keyword in description or keyword in class_name 
                     for keyword in ['rsi', 'momentum', 'macd']):
                categories['Momentum'].append(name)
            elif any(keyword in description or keyword in class_name 
                     for keyword in ['bollinger', 'volatility', 'squeeze']):
                categories['Volatility'].append(name)
            else:
                categories['Other'].append(name)
        
        # Remove empty categories
        catalog['categories'] = {k: v for k, v in categories.items() if v}
        
        # Add detailed strategy information
        for name, metadata in self._strategy_metadata.items():
            catalog['strategies'][name] = {
                **metadata,
                'parameter_recommendations': self.get_parameter_recommendations(name)
            }
        
        return catalog
    
    def print_strategy_summary(self):
        """Print a formatted summary of all registered strategies."""
        print_info("📊 Strategy Registry Summary")
        print_info("=" * 50)
        
        catalog = self.export_strategy_catalog()
        
        print(f"Total Strategies: {catalog['total_strategies']}")
        print()
        
        for category, strategies in catalog['categories'].items():
            print_info(f"📈 {category} ({len(strategies)} strategies)")
            for strategy in strategies:
                metadata = self._strategy_metadata[strategy]
                description = metadata.get('description', 'No description')
                print(f"  • {strategy}: {description}")
            print()
        
        print_info("🔧 Usage Examples:")
        print("from src.strategies.strategy_registry import StrategyRegistry")
        print("registry = StrategyRegistry()")
        print()
        print("# List all strategies")
        print("strategies = registry.list_strategies()")
        print()
        print("# Create a strategy")
        print("strategy = registry.create_strategy('MovingAverageCrossover', {")
        print("    'fast_period': 10, 'slow_period': 20")
        print("})")
        print()
        print("# Search strategies")
        print("rsi_strategies = registry.search_strategies('rsi')")


# Global registry instance
strategy_registry = StrategyRegistry()


# Convenience functions for easy access
def list_strategies() -> List[str]:
    """Get list of all available strategies."""
    return strategy_registry.list_strategies()


def create_strategy(name: str, parameters: Dict[str, Any] = None) -> Optional[BaseStrategy]:
    """Create a strategy instance."""
    return strategy_registry.create_strategy(name, parameters)


def get_strategy_info(name: str) -> Optional[Dict[str, Any]]:
    """Get information about a strategy."""
    return strategy_registry.get_strategy_info(name)


def search_strategies(keyword: str) -> List[str]:
    """Search for strategies by keyword."""
    return strategy_registry.search_strategies(keyword)


def get_strategies_by_type(strategy_type: str) -> List[str]:
    """Get strategies by type."""
    return strategy_registry.get_strategies_by_type(strategy_type)


# Execution Steps:
# 1. Place this file in src/strategies/strategy_registry.py
# 2. The registry automatically discovers and registers all built-in strategies
# 3. Usage examples:
#    from src.strategies.strategy_registry import strategy_registry, create_strategy
#    
#    # List all available strategies
#    strategies = strategy_registry.list_strategies()
#    print(strategies)
#    
#    # Create a strategy with parameters
#    ma_strategy = create_strategy('MovingAverageCrossover', {
#        'fast_period': 5,
#        'slow_period': 15,
#        'position_size_pct': 0.8
#    })
#    
#    # Search for RSI strategies
#    rsi_strategies = search_strategies('rsi')
#    
#    # Get parameter recommendations
#    recommendations = strategy_registry.get_parameter_recommendations('RSIStrategy')
#    
#    # Print strategy summary
#    strategy_registry.print_strategy_summary()
# 4. The registry validates strategies and provides parameter recommendations
# 5. Makes it easy to discover and create strategies for backtesting