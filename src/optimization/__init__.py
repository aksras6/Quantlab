# src/optimization/__init__.py
"""Parameter optimization package for the algorithmic trading system."""

from .optimizer import (
    ParameterOptimizer, ParameterRange, OptimizationConfig, OptimizationResult,
    create_parameter_range, optimize_strategy_parameters
)
from .genetic_optimizer import (
    GeneticOptimizer, GeneticConfig, Individual, 
    optimize_with_genetic_algorithm
)
from .optimization_manager import (
    OptimizationManager, OptimizationJob, 
    quick_optimize, compare_strategies, optimize_with_both_methods
)

__all__ = [
    # Core optimization
    'ParameterOptimizer', 'ParameterRange', 'OptimizationConfig', 'OptimizationResult',
    'create_parameter_range', 'optimize_strategy_parameters',
    
    # Genetic algorithm
    'GeneticOptimizer', 'GeneticConfig', 'Individual', 
    'optimize_with_genetic_algorithm',
    
    # Optimization manager
    'OptimizationManager', 'OptimizationJob',
    'quick_optimize', 'compare_strategies', 'optimize_with_both_methods'
]