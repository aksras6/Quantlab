"""Genetic Algorithm optimizer for trading strategy parameters."""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass
import random
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

# Handle imports carefully to avoid circular imports
try:
    from .optimizer import ParameterRange, OptimizationConfig, OptimizationResult
    from ..strategies.strategy_registry import create_strategy
    from ..backtesting.engine import BacktestingEngine, BacktestConfig
    from ..utils.helpers import print_success, print_warning, print_error, print_info
except ImportError:
    # For standalone usage
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    
    from optimization.optimizer import ParameterRange, OptimizationConfig, OptimizationResult
    from strategies.strategy_registry import create_strategy
    from backtesting.engine import BacktestingEngine, BacktestConfig
    from utils.helpers import print_success, print_warning, print_error, print_info


@dataclass
class GeneticConfig:
    """Configuration for genetic algorithm optimization."""
    population_size: int = 50
    generations: int = 20
    mutation_rate: float = 0.1
    crossover_rate: float = 0.8
    elitism_rate: float = 0.2  # Percentage of best individuals to keep
    tournament_size: int = 3
    convergence_threshold: float = 0.001  # Stop if improvement < threshold for 5 generations
    convergence_patience: int = 5
    
    # Diversity maintenance
    maintain_diversity: bool = True
    diversity_threshold: float = 0.1  # Minimum diversity to maintain
    penalty_factor: float = 0.5  # Penalty for similar individuals


class Individual:
    """Represents an individual (parameter set) in the genetic algorithm."""
    
    def __init__(self, parameters: Dict[str, Any], parameter_ranges: List[ParameterRange]):
        self.parameters = parameters
        self.parameter_ranges = parameter_ranges
        self.fitness: float = -999.0
        self.backtest_results: Optional[Dict[str, Any]] = None
        self.age: int = 0
        self.is_evaluated: bool = False
    
    def mutate(self, mutation_rate: float) -> 'Individual':
        """Create a mutated copy of this individual."""
        new_params = self.parameters.copy()
        
        for param_range in self.parameter_ranges:
            if random.random() < mutation_rate:
                # Mutate this parameter
                if param_range.values:
                    # Discrete parameter
                    current_idx = param_range.values.index(new_params[param_range.name])
                    # Choose a nearby value
                    mutation_range = max(1, len(param_range.values) // 10)
                    min_idx = max(0, current_idx - mutation_range)
                    max_idx = min(len(param_range.values) - 1, current_idx + mutation_range)
                    new_idx = random.randint(min_idx, max_idx)
                    new_params[param_range.name] = param_range.values[new_idx]
                else:
                    # Continuous parameter - add Gaussian noise
                    current_value = new_params[param_range.name]
                    param_range_size = param_range.end - param_range.start
                    noise_std = param_range_size * 0.1  # 10% of range as std
                    noise = random.gauss(0, noise_std)
                    new_value = current_value + noise
                    new_value = max(param_range.start, min(param_range.end, new_value))
                    
                    # Round to appropriate precision
                    if isinstance(param_range.start, int):
                        new_value = int(round(new_value))
                    
                    new_params[param_range.name] = new_value
        
        return Individual(new_params, self.parameter_ranges)
    
    def crossover(self, other: 'Individual', crossover_rate: float) -> Tuple['Individual', 'Individual']:
        """Create two offspring through crossover with another individual."""
        if random.random() > crossover_rate:
            # No crossover, return copies of parents
            return Individual(self.parameters.copy(), self.parameter_ranges), \
                   Individual(other.parameters.copy(), self.parameter_ranges)
        
        child1_params = {}
        child2_params = {}
        
        for param_range in self.parameter_ranges:
            param_name = param_range.name
            
            if random.random() < 0.5:
                # Inherit from first parent
                child1_params[param_name] = self.parameters[param_name]
                child2_params[param_name] = other.parameters[param_name]
            else:
                # Inherit from second parent
                child1_params[param_name] = other.parameters[param_name]
                child2_params[param_name] = self.parameters[param_name]
        
        return Individual(child1_params, self.parameter_ranges), \
               Individual(child2_params, self.parameter_ranges)
    
    def distance_to(self, other: 'Individual') -> float:
        """Calculate normalized distance to another individual."""
        total_distance = 0.0
        
        for param_range in self.parameter_ranges:
            param_name = param_range.name
            val1 = self.parameters[param_name]
            val2 = other.parameters[param_name]
            
            if param_range.values:
                # Discrete parameter - use index distance
                idx1 = param_range.values.index(val1)
                idx2 = param_range.values.index(val2)
                distance = abs(idx1 - idx2) / (len(param_range.values) - 1)
            else:
                # Continuous parameter - normalized distance
                param_range_size = param_range.end - param_range.start
                distance = abs(val1 - val2) / param_range_size if param_range_size > 0 else 0
            
            total_distance += distance
        
        return total_distance / len(self.parameter_ranges)


class GeneticOptimizer:
    """
    Genetic Algorithm optimizer for trading strategy parameters.
    
    Advantages over grid search:
    - Explores parameter space more efficiently
    - Can find global optima better than local search
    - Handles large parameter spaces well
    - Maintains population diversity
    - Adaptive search process
    """
    
    def __init__(self, genetic_config: GeneticConfig = None, optimization_config: OptimizationConfig = None):
        """
        Initialize genetic optimizer.
        
        Args:
            genetic_config: Genetic algorithm configuration
            optimization_config: General optimization configuration
        """
        self.genetic_config = genetic_config or GeneticConfig()
        self.optimization_config = optimization_config or OptimizationConfig()
        self.logger = logging.getLogger(__name__)
        
        # Evolution tracking
        self.population: List[Individual] = []
        self.generation_history: List[Dict[str, Any]] = []
        self.best_individual: Optional[Individual] = None
        self.convergence_counter: int = 0
        
        self.logger.info("Genetic optimizer initialized")
    
    def optimize_strategy(self, strategy_name: str, data: pd.DataFrame,
                         parameter_ranges: List[ParameterRange],
                         backtest_config: BacktestConfig = None) -> Dict[str, Any]:
        """
        Optimize strategy parameters using genetic algorithm.
        
        Args:
            strategy_name: Name of strategy to optimize
            data: Historical market data
            parameter_ranges: List of parameter ranges to optimize
            backtest_config: Backtesting configuration
            
        Returns:
            Dictionary with optimization results
        """
        print_info(f"🧬 Starting genetic algorithm optimization for {strategy_name}")
        start_time = time.time()
        
        # Initialize population
        self._initialize_population(parameter_ranges)
        
        # Evolution loop
        for generation in range(self.genetic_config.generations):
            generation_start = time.time()
            
            # Evaluate population fitness
            self._evaluate_population(strategy_name, data, backtest_config)
            
            # Track generation statistics
            gen_stats = self._calculate_generation_statistics(generation)
            self.generation_history.append(gen_stats)
            
            # Check for convergence
            if self._check_convergence():
                print_info(f"Converged after {generation + 1} generations")
                break
            
            # Create next generation
            if generation < self.genetic_config.generations - 1:
                self._create_next_generation()
            
            generation_time = time.time() - generation_start
            print_info(f"Generation {generation + 1}/{self.genetic_config.generations} "
                      f"completed in {generation_time:.1f}s. "
                      f"Best fitness: {gen_stats['best_fitness']:.4f}")
        
        # Compile results
        optimization_time = time.time() - start_time
        results = self._compile_results(strategy_name, optimization_time)
        
        print_success(f"✅ Genetic optimization completed in {optimization_time:.1f}s")
        print_info(f"Best fitness: {self.best_individual.fitness:.4f}")
        
        return results
    
    def _initialize_population(self, parameter_ranges: List[ParameterRange]):
        """Initialize the population with random individuals."""
        print_info(f"Initializing population of {self.genetic_config.population_size} individuals")
        
        self.population = []
        
        for _ in range(self.genetic_config.population_size):
            # Generate random parameters
            parameters = {}
            for param_range in parameter_ranges:
                if param_range.values:
                    # Discrete parameter
                    parameters[param_range.name] = random.choice(param_range.values)
                else:
                    # Continuous parameter
                    if isinstance(param_range.start, int):
                        # Integer parameter
                        value = random.randint(param_range.start, param_range.end)
                    else:
                        # Float parameter
                        value = random.uniform(param_range.start, param_range.end)
                    parameters[param_range.name] = value
            
            individual = Individual(parameters, parameter_ranges)
            self.population.append(individual)
    
    def _evaluate_population(self, strategy_name: str, data: pd.DataFrame, 
                           backtest_config: BacktestConfig):
        """Evaluate fitness for all individuals in the population."""
        unevaluated = [ind for ind in self.population if not ind.is_evaluated]
        
        if not unevaluated:
            return
        
        print_info(f"Evaluating {len(unevaluated)} individuals...")
        
        if self.optimization_config.max_workers > 1:
            self._evaluate_population_parallel(strategy_name, data, backtest_config, unevaluated)
        else:
            self._evaluate_population_sequential(strategy_name, data, backtest_config, unevaluated)
        
        # Update best individual
        for individual in self.population:
            if individual.fitness > (self.best_individual.fitness if self.best_individual else -999):
                self.best_individual = individual
    
    def _evaluate_population_parallel(self, strategy_name: str, data: pd.DataFrame,
                                    backtest_config: BacktestConfig, individuals: List[Individual]):
        """Evaluate population fitness in parallel."""
        with ProcessPoolExecutor(max_workers=self.optimization_config.max_workers) as executor:
            future_to_individual = {
                executor.submit(self._evaluate_individual, strategy_name, data.copy(), 
                              individual.parameters, backtest_config): individual
                for individual in individuals
            }
            
            for future in as_completed(future_to_individual):
                individual = future_to_individual[future]
                try:
                    fitness, results = future.result()
                    individual.fitness = fitness
                    individual.backtest_results = results
                    individual.is_evaluated = True
                except Exception as e:
                    self.logger.error(f"Error evaluating individual {individual.parameters}: {e}")
                    individual.fitness = -999
                    individual.is_evaluated = True
    
    def _evaluate_population_sequential(self, strategy_name: str, data: pd.DataFrame,
                                      backtest_config: BacktestConfig, individuals: List[Individual]):
        """Evaluate population fitness sequentially."""
        for individual in individuals:
            try:
                fitness, results = self._evaluate_individual(strategy_name, data, 
                                                           individual.parameters, backtest_config)
                individual.fitness = fitness
                individual.backtest_results = results
                individual.is_evaluated = True
            except Exception as e:
                self.logger.error(f"Error evaluating individual {individual.parameters}: {e}")
                individual.fitness = -999
                individual.is_evaluated = True
    
    def _evaluate_individual(self, strategy_name: str, data: pd.DataFrame,
                           parameters: Dict[str, Any], backtest_config: BacktestConfig) -> Tuple[float, Dict]:
        """Evaluate a single individual's fitness."""
        try:
            # Create strategy
            strategy = create_strategy(strategy_name, parameters)
            if strategy is None:
                return -999, {}
            
            # Run backtest
            engine = BacktestingEngine(backtest_config or BacktestConfig())
            results = engine.run_backtest(strategy, data)
            
            if not results:
                return -999, {}
            
            # Calculate fitness (same as objective score in grid search)
            fitness = self._calculate_fitness(results)
            
            # Apply diversity penalty if enabled
            if self.genetic_config.maintain_diversity:
                diversity_penalty = self._calculate_diversity_penalty(parameters)
                fitness -= diversity_penalty
            
            return fitness, results
        
        except Exception as e:
            self.logger.error(f"Error in individual evaluation: {e}")
            return -999, {}
    
    def _calculate_fitness(self, backtest_results: Dict[str, Any]) -> float:
        """Calculate fitness score for an individual."""
        metrics = backtest_results.get('performance_metrics', {})
        
        # Primary metric
        primary_score = metrics.get(self.optimization_config.primary_metric, -999)
        
        # Penalties
        max_drawdown = abs(metrics.get('max_drawdown', 0))
        if max_drawdown > self.optimization_config.max_drawdown_threshold:
            drawdown_penalty = (max_drawdown - self.optimization_config.max_drawdown_threshold) * 10
            primary_score -= drawdown_penalty
        
        # Trade count penalty
        total_trades = backtest_results.get('total_trades', 0)
        if total_trades < self.optimization_config.min_trades:
            trade_penalty = (self.optimization_config.min_trades - total_trades) * 0.1
            primary_score -= trade_penalty
        
        # Secondary metric bonus
        secondary_score = metrics.get(self.optimization_config.secondary_metric, 0)
        if self.optimization_config.secondary_metric.endswith('_pct'):
            secondary_score = secondary_score / 100
        
        # Combined fitness
        fitness = 0.8 * primary_score + 0.2 * secondary_score
        
        return fitness
    
    def _calculate_diversity_penalty(self, parameters: Dict[str, Any]) -> float:
        """Calculate penalty for lack of diversity."""
        if not self.population:
            return 0.0
        
        # Create temporary individual to calculate distances
        temp_individual = Individual(parameters, self.population[0].parameter_ranges)
        
        # Find minimum distance to existing population
        min_distance = float('inf')
        for individual in self.population:
            if individual.is_evaluated:
                distance = temp_individual.distance_to(individual)
                min_distance = min(min_distance, distance)
        
        # Apply penalty if too similar to existing individuals
        if min_distance < self.genetic_config.diversity_threshold:
            penalty = (self.genetic_config.diversity_threshold - min_distance) * self.genetic_config.penalty_factor
            return penalty
        
        return 0.0
    
    def _calculate_generation_statistics(self, generation: int) -> Dict[str, Any]:
        """Calculate statistics for the current generation."""
        fitnesses = [ind.fitness for ind in self.population if ind.is_evaluated and ind.fitness > -999]
        
        if not fitnesses:
            return {
                'generation': generation,
                'best_fitness': -999,
                'avg_fitness': -999,
                'worst_fitness': -999,
                'fitness_std': 0,
                'population_diversity': 0
            }
        
        # Calculate diversity
        diversity = self._calculate_population_diversity()
        
        return {
            'generation': generation,
            'best_fitness': max(fitnesses),
            'avg_fitness': np.mean(fitnesses),
            'worst_fitness': min(fitnesses),
            'fitness_std': np.std(fitnesses),
            'population_diversity': diversity,
            'valid_individuals': len(fitnesses)
        }
    
    def _calculate_population_diversity(self) -> float:
        """Calculate the diversity of the current population."""
        if len(self.population) < 2:
            return 0.0
        
        total_distance = 0.0
        comparisons = 0
        
        for i in range(len(self.population)):
            for j in range(i + 1, len(self.population)):
                distance = self.population[i].distance_to(self.population[j])
                total_distance += distance
                comparisons += 1
        
        return total_distance / comparisons if comparisons > 0 else 0.0
    
    def _check_convergence(self) -> bool:
        """Check if the algorithm has converged."""
        if len(self.generation_history) < 2:
            return False
        
        # Check if improvement is below threshold
        current_best = self.generation_history[-1]['best_fitness']
        previous_best = self.generation_history[-2]['best_fitness']
        
        improvement = current_best - previous_best
        
        if improvement < self.genetic_config.convergence_threshold:
            self.convergence_counter += 1
        else:
            self.convergence_counter = 0
        
        return self.convergence_counter >= self.genetic_config.convergence_patience
    
    def _create_next_generation(self):
        """Create the next generation through selection, crossover, and mutation."""
        new_population = []
        
        # Elitism - keep best individuals
        elite_count = int(self.genetic_config.population_size * self.genetic_config.elitism_rate)
        elite_individuals = self._select_elite(elite_count)
        new_population.extend(elite_individuals)
        
        # Fill rest of population through crossover and mutation
        while len(new_population) < self.genetic_config.population_size:
            # Tournament selection
            parent1 = self._tournament_selection()
            parent2 = self._tournament_selection()
            
            # Crossover
            child1, child2 = parent1.crossover(parent2, self.genetic_config.crossover_rate)
            
            # Mutation
            if random.random() < self.genetic_config.mutation_rate:
                child1 = child1.mutate(self.genetic_config.mutation_rate)
            if random.random() < self.genetic_config.mutation_rate:
                child2 = child2.mutate(self.genetic_config.mutation_rate)
            
            # Add children to new population
            if len(new_population) < self.genetic_config.population_size:
                new_population.append(child1)
            if len(new_population) < self.genetic_config.population_size:
                new_population.append(child2)
        
        # Age all individuals
        for individual in new_population:
            individual.age += 1
        
        self.population = new_population[:self.genetic_config.population_size]
    
    def _select_elite(self, count: int) -> List[Individual]:
        """Select the best individuals for elitism."""
        valid_individuals = [ind for ind in self.population if ind.is_evaluated and ind.fitness > -999]
        valid_individuals.sort(key=lambda x: x.fitness, reverse=True)
        
        elite = []
        for individual in valid_individuals[:count]:
            # Create a copy to avoid modifying the original
            elite_copy = Individual(individual.parameters.copy(), individual.parameter_ranges)
            elite_copy.fitness = individual.fitness
            elite_copy.backtest_results = individual.backtest_results
            elite_copy.is_evaluated = True
            elite_copy.age = individual.age
            elite.append(elite_copy)
        
        return elite
    
    def _tournament_selection(self) -> Individual:
        """Select an individual using tournament selection."""
        tournament_size = min(self.genetic_config.tournament_size, len(self.population))
        tournament = random.sample(self.population, tournament_size)
        
        # Select best individual from tournament
        valid_tournament = [ind for ind in tournament if ind.is_evaluated and ind.fitness > -999]
        
        if not valid_tournament:
            return random.choice(tournament)
        
        return max(valid_tournament, key=lambda x: x.fitness)
    
    def _compile_results(self, strategy_name: str, optimization_time: float) -> Dict[str, Any]:
        """Compile final optimization results."""
        if not self.best_individual:
            return {}
        
        # Get top individuals
        valid_individuals = [ind for ind in self.population if ind.is_evaluated and ind.fitness > -999]
        valid_individuals.sort(key=lambda x: x.fitness, reverse=True)
        
        # Convert to OptimizationResult format for consistency
        top_results = []
        for individual in valid_individuals[:10]:
            if individual.backtest_results:
                result = OptimizationResult(
                    parameters=individual.parameters,
                    backtest_results=individual.backtest_results,
                    objective_score=individual.fitness,
                    metrics=self._extract_metrics(individual.backtest_results),
                    is_valid=True
                )
                top_results.append(result)
        
        return {
            'strategy_name': strategy_name,
            'optimization_method': 'genetic_algorithm',
            'genetic_config': self.genetic_config,
            'optimization_config': self.optimization_config,
            'best_parameters': self.best_individual.parameters,
            'best_fitness': self.best_individual.fitness,
            'best_result': top_results[0] if top_results else None,
            'top_10_results': top_results,
            'optimization_time': optimization_time,
            'generations_completed': len(self.generation_history),
            'generation_history': self.generation_history,
            'final_population_diversity': self._calculate_population_diversity(),
            'convergence_achieved': self.convergence_counter >= self.genetic_config.convergence_patience
        }
    
    def _extract_metrics(self, backtest_results: Dict[str, Any]) -> Dict[str, float]:
        """Extract key metrics from backtest results."""
        metrics = backtest_results.get('performance_metrics', {})
        
        return {
            'total_return_pct': backtest_results.get('total_return_pct', 0),
            'annualized_return_pct': metrics.get('annualized_return_pct', 0),
            'annualized_sharpe_ratio': metrics.get('annualized_sharpe_ratio', 0),
            'annualized_sortino_ratio': metrics.get('annualized_sortino_ratio', 0),
            'calmar_ratio': metrics.get('calmar_ratio', 0),
            'max_drawdown_pct': metrics.get('max_drawdown_pct', 0),
            'win_rate': backtest_results.get('win_rate', 0),
            'total_trades': backtest_results.get('total_trades', 0)
        }
    
    def get_evolution_report(self) -> str:
        """Generate a report showing the evolution process."""
        if not self.generation_history:
            return "No evolution data available."
        
        report = []
        report.append("🧬 GENETIC ALGORITHM EVOLUTION REPORT")
        report.append("=" * 50)
        
        # Configuration
        report.append(f"Population Size: {self.genetic_config.population_size}")
        report.append(f"Generations: {len(self.generation_history)}")
        report.append(f"Mutation Rate: {self.genetic_config.mutation_rate}")
        report.append(f"Crossover Rate: {self.genetic_config.crossover_rate}")
        report.append(f"Elitism Rate: {self.genetic_config.elitism_rate}")
        report.append("")
        
        # Evolution progress
        report.append("📈 EVOLUTION PROGRESS:")
        report.append(f"{'Gen':<4} {'Best':<10} {'Avg':<10} {'Diversity':<10} {'Valid':<6}")
        report.append("-" * 45)
        
        for gen_data in self.generation_history:
            report.append(f"{gen_data['generation']+1:<4} "
                         f"{gen_data['best_fitness']:<10.4f} "
                         f"{gen_data['avg_fitness']:<10.4f} "
                         f"{gen_data['population_diversity']:<10.4f} "
                         f"{gen_data['valid_individuals']:<6}")
        
        report.append("")
        
        # Best individual
        if self.best_individual:
            report.append("🏆 BEST INDIVIDUAL:")
            for param, value in self.best_individual.parameters.items():
                report.append(f"  • {param}: {value}")
            report.append(f"  • Fitness: {self.best_individual.fitness:.4f}")
            report.append("")
        
        # Evolution insights
        report.append("🔍 EVOLUTION INSIGHTS:")
        
        if len(self.generation_history) > 1:
            first_gen = self.generation_history[0]
            last_gen = self.generation_history[-1]
            
            fitness_improvement = last_gen['best_fitness'] - first_gen['best_fitness']
            diversity_change = last_gen['population_diversity'] - first_gen['population_diversity']
            
            report.append(f"  • Total fitness improvement: {fitness_improvement:.4f}")
            report.append(f"  • Diversity change: {diversity_change:+.4f}")
            
            # Check for convergence
            if self.convergence_counter >= self.genetic_config.convergence_patience:
                report.append("  • Algorithm converged (improvement threshold reached)")
            else:
                report.append("  • Algorithm completed without convergence")
        
        # Recommendations
        report.append("")
        report.append("💡 RECOMMENDATIONS:")
        if self.generation_history:
            final_diversity = self.generation_history[-1]['population_diversity']
            if final_diversity < 0.1:
                report.append("  • Low final diversity - consider increasing mutation rate")
            if len(self.generation_history) < self.genetic_config.generations:
                report.append("  • Early convergence - parameters may be well-optimized")
            else:
                report.append("  • Consider increasing generations for better optimization")
        
        return "\n".join(report)
    
    def save_evolution_data(self, filepath: str) -> bool:
        """Save evolution data for analysis."""
        try:
            import json
            from pathlib import Path
            
            data = {
                'genetic_config': {
                    'population_size': self.genetic_config.population_size,
                    'generations': self.genetic_config.generations,
                    'mutation_rate': self.genetic_config.mutation_rate,
                    'crossover_rate': self.genetic_config.crossover_rate,
                    'elitism_rate': self.genetic_config.elitism_rate
                },
                'generation_history': self.generation_history,
                'best_parameters': self.best_individual.parameters if self.best_individual else {},
                'best_fitness': self.best_individual.fitness if self.best_individual else -999,
                'final_population': [
                    {
                        'parameters': ind.parameters,
                        'fitness': ind.fitness,
                        'age': ind.age
                    }
                    for ind in self.population if ind.is_evaluated
                ]
            }
            
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            print_success(f"Evolution data saved to {filepath}")
            return True
        
        except Exception as e:
            print_error(f"Failed to save evolution data: {e}")
            return False


# Convenience functions
def optimize_with_genetic_algorithm(strategy_name: str, data: pd.DataFrame,
                                   parameter_ranges: List[ParameterRange],
                                   genetic_config: GeneticConfig = None,
                                   optimization_config: OptimizationConfig = None) -> Dict[str, Any]:
    """Convenient function to run genetic algorithm optimization."""
    optimizer = GeneticOptimizer(genetic_config, optimization_config)
    return optimizer.optimize_strategy(strategy_name, data, parameter_ranges)


# Execution Steps:
# 1. Place this file in src/optimization/genetic_optimizer.py
# 2. This provides genetic algorithm optimization as an alternative to grid search:
#    - More efficient for large parameter spaces
#    - Better at finding global optima
#    - Maintains population diversity
#    - Adaptive search process
#    - Convergence detection
# 3. Usage example:
#    from src.optimization.genetic_optimizer import GeneticOptimizer, GeneticConfig
#    from src.optimization.optimizer import ParameterRange, OptimizationConfig
#    
#    # Configure genetic algorithm
#    genetic_config = GeneticConfig(
#        population_size=30,
#        generations=15,
#        mutation_rate=0.15,
#        crossover_rate=0.8
#    )
#    
#    # Define parameter ranges
#    ranges = [
#        ParameterRange('fast_period', 5, 20, 1),
#        ParameterRange('slow_period', 15, 50, 5)
#    ]
#    
#    # Run optimization
#    optimizer = GeneticOptimizer(genetic_config)
#    results = optimizer.optimize_strategy('MovingAverageCrossover', data, ranges)
#    
#    # Get evolution report
#    report = optimizer.get_evolution_report()
#    print(report)
# 4. Advantages over grid search:
#    - Handles large parameter spaces efficiently
#    - Explores promising regions more thoroughly
#    - Less likely to get stuck in local optima
#    - Provides insights into parameter evolution
# 5. Use when grid search is too computationally expensive