"""Unified optimization manager that coordinates different optimization methods."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import logging
import time
import json

# Handle imports carefully to avoid circular imports
try:
    from .optimizer import ParameterOptimizer, ParameterRange, OptimizationConfig, OptimizationResult
    from .genetic_optimizer import GeneticOptimizer, GeneticConfig
    from ..strategies.strategy_registry import strategy_registry, get_strategy_info
    from ..backtesting.engine import BacktestConfig
    from ..utils.helpers import print_success, print_warning, print_error, print_info
except ImportError:
    # For standalone usage
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    
    from optimization.optimizer import ParameterOptimizer, ParameterRange, OptimizationConfig, OptimizationResult
    from optimization.genetic_optimizer import GeneticOptimizer, GeneticConfig
    from strategies.strategy_registry import strategy_registry, get_strategy_info
    from backtesting.engine import BacktestConfig
    from utils.helpers import print_success, print_warning, print_error, print_info


@dataclass
class OptimizationJob:
    """Represents an optimization job configuration."""
    strategy_name: str
    data: pd.DataFrame
    parameter_ranges: List[ParameterRange]
    method: str = 'grid_search'  # 'grid_search' or 'genetic_algorithm'
    backtest_config: Optional[BacktestConfig] = None
    optimization_config: Optional[OptimizationConfig] = None
    genetic_config: Optional[GeneticConfig] = None
    job_id: Optional[str] = None
    description: str = ""


class OptimizationManager:
    """
    Unified manager for parameter optimization across multiple strategies and methods.
    
    Features:
    - Supports multiple optimization algorithms
    - Batch optimization across multiple strategies
    - Results comparison and ranking
    - Automatic parameter range generation
    - Results persistence and loading
    - Performance benchmarking
    """
    
    def __init__(self, results_dir: str = "optimization_results"):
        """
        Initialize optimization manager.
        
        Args:
            results_dir: Directory to store optimization results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Results storage
        self.completed_jobs: Dict[str, Dict[str, Any]] = {}
        self.job_history: List[OptimizationJob] = []
        
        self.logger.info(f"Optimization manager initialized with results dir: {self.results_dir}")
    
    def run_optimization(self, job: OptimizationJob) -> Dict[str, Any]:
        """
        Run a single optimization job.
        
        Args:
            job: Optimization job configuration
            
        Returns:
            Optimization results
        """
        # Generate job ID if not provided
        if not job.job_id:
            job.job_id = f"{job.strategy_name}_{job.method}_{int(time.time())}"
        
        print_info(f"🚀 Starting optimization job: {job.job_id}")
        print_info(f"Strategy: {job.strategy_name}, Method: {job.method}")
        
        # Validate job
        if not self._validate_job(job):
            return {}
        
        start_time = time.time()
        
        try:
            # Run optimization based on method
            if job.method == 'grid_search':
                results = self._run_grid_search(job)
            elif job.method == 'genetic_algorithm':
                results = self._run_genetic_algorithm(job)
            else:
                print_error(f"Unknown optimization method: {job.method}")
                return {}
            
            if results:
                # Add job metadata
                results['job_id'] = job.job_id
                results['job_description'] = job.description
                results['optimization_method'] = job.method
                results['execution_time'] = time.time() - start_time
                
                # Store results
                self.completed_jobs[job.job_id] = results
                self.job_history.append(job)
                
                # Save results to file
                self._save_job_results(job.job_id, results)
                
                print_success(f"✅ Optimization job completed: {job.job_id}")
                return results
            else:
                print_error(f"Optimization job failed: {job.job_id}")
                return {}
        
        except Exception as e:
            print_error(f"Error in optimization job {job.job_id}: {str(e)}")
            self.logger.error(f"Optimization job failed: {e}", exc_info=True)
            return {}
    
    def run_batch_optimization(self, jobs: List[OptimizationJob]) -> Dict[str, Dict[str, Any]]:
        """
        Run multiple optimization jobs in batch.
        
        Args:
            jobs: List of optimization jobs
            
        Returns:
            Dictionary mapping job IDs to results
        """
        print_info(f"🔄 Starting batch optimization: {len(jobs)} jobs")
        
        batch_results = {}
        
        for i, job in enumerate(jobs):
            print_info(f"\nJob {i+1}/{len(jobs)}: {job.strategy_name} ({job.method})")
            
            result = self.run_optimization(job)
            if result:
                batch_results[job.job_id] = result
            
            # Progress update
            progress = ((i + 1) / len(jobs)) * 100
            print_info(f"Batch progress: {progress:.1f}%")
        
        print_success(f"✅ Batch optimization completed: {len(batch_results)}/{len(jobs)} successful")
        
        # Generate batch comparison report
        if len(batch_results) > 1:
            comparison = self.compare_optimization_results(list(batch_results.keys()))
            batch_results['_batch_comparison'] = comparison
        
        return batch_results
    
    def auto_optimize_strategy(self, strategy_name: str, data: pd.DataFrame,
                              method: str = 'grid_search',
                              optimization_intensity: str = 'medium') -> Dict[str, Any]:
        """
        Automatically optimize a strategy with sensible default parameter ranges.
        
        Args:
            strategy_name: Name of strategy to optimize
            data: Market data for optimization
            method: Optimization method ('grid_search' or 'genetic_algorithm')
            optimization_intensity: 'light', 'medium', or 'heavy'
            
        Returns:
            Optimization results
        """
        print_info(f"🤖 Auto-optimizing {strategy_name} with {optimization_intensity} intensity")
        
        # Get strategy info and generate parameter ranges
        parameter_ranges = self._generate_auto_parameter_ranges(strategy_name, optimization_intensity)
        
        if not parameter_ranges:
            print_error(f"Could not generate parameter ranges for {strategy_name}")
            return {}
        
        # Configure optimization based on intensity
        optimization_config, genetic_config = self._get_intensity_configs(optimization_intensity)
        
        # Create and run job
        job = OptimizationJob(
            strategy_name=strategy_name,
            data=data,
            parameter_ranges=parameter_ranges,
            method=method,
            optimization_config=optimization_config,
            genetic_config=genetic_config,
            description=f"Auto-optimization ({optimization_intensity} intensity)"
        )
        
        return self.run_optimization(job)
    
    def compare_optimization_results(self, job_ids: List[str]) -> Dict[str, Any]:
        """
        Compare results from multiple optimization jobs.
        
        Args:
            job_ids: List of job IDs to compare
            
        Returns:
            Comparison analysis
        """
        print_info(f"📊 Comparing {len(job_ids)} optimization results")
        
        valid_results = []
        for job_id in job_ids:
            if job_id in self.completed_jobs:
                valid_results.append((job_id, self.completed_jobs[job_id]))
            else:
                print_warning(f"Job ID not found: {job_id}")
        
        if len(valid_results) < 2:
            print_warning("Need at least 2 valid results for comparison")
            return {}
        
        comparison = {
            'job_count': len(valid_results),
            'strategy_comparison': {},
            'method_comparison': {},
            'best_overall': {},
            'rankings': {}
        }
        
        # Extract key metrics for comparison
        job_metrics = []
        for job_id, results in valid_results:
            best_result = results.get('best_result')
            if best_result and best_result.metrics:
                job_metrics.append({
                    'job_id': job_id,
                    'strategy_name': results.get('strategy_name', ''),
                    'method': results.get('optimization_method', ''),
                    'total_return_pct': best_result.metrics.get('total_return_pct', 0),
                    'sharpe_ratio': best_result.metrics.get('annualized_sharpe_ratio', 0),
                    'max_drawdown_pct': best_result.metrics.get('max_drawdown_pct', 0),
                    'win_rate': best_result.metrics.get('win_rate', 0),
                    'total_trades': best_result.metrics.get('total_trades', 0),
                    'parameters': best_result.parameters,
                    'execution_time': results.get('execution_time', 0)
                })
        
        if not job_metrics:
            return comparison
        
        # Strategy comparison
        strategy_groups = {}
        for metric in job_metrics:
            strategy = metric['strategy_name']
            if strategy not in strategy_groups:
                strategy_groups[strategy] = []
            strategy_groups[strategy].append(metric)
        
        for strategy, metrics in strategy_groups.items():
            best_for_strategy = max(metrics, key=lambda x: x['sharpe_ratio'])
            comparison['strategy_comparison'][strategy] = {
                'best_job_id': best_for_strategy['job_id'],
                'best_sharpe': best_for_strategy['sharpe_ratio'],
                'best_return_pct': best_for_strategy['total_return_pct'],
                'best_parameters': best_for_strategy['parameters'],
                'optimization_count': len(metrics)
            }
        
        # Method comparison
        method_groups = {}
        for metric in job_metrics:
            method = metric['method']
            if method not in method_groups:
                method_groups[method] = []
            method_groups[method].append(metric)
        
        for method, metrics in method_groups.items():
            sharpe_ratios = [m['sharpe_ratio'] for m in metrics]
            execution_times = [m['execution_time'] for m in metrics]
            comparison['method_comparison'][method] = {
                'avg_sharpe': np.mean(sharpe_ratios),
                'best_sharpe': max(sharpe_ratios),
                'avg_execution_time': np.mean(execution_times),
                'job_count': len(metrics)
            }
        
        # Overall best
        overall_best = max(job_metrics, key=lambda x: x['sharpe_ratio'])
        comparison['best_overall'] = {
            'job_id': overall_best['job_id'],
            'strategy_name': overall_best['strategy_name'],
            'method': overall_best['method'],
            'sharpe_ratio': overall_best['sharpe_ratio'],
            'total_return_pct': overall_best['total_return_pct'],
            'parameters': overall_best['parameters']
        }
        
        # Rankings
        rankings = {
            'by_sharpe_ratio': sorted(job_metrics, key=lambda x: x['sharpe_ratio'], reverse=True)[:10],
            'by_return': sorted(job_metrics, key=lambda x: x['total_return_pct'], reverse=True)[:10],
            'by_risk_adjusted': sorted(job_metrics, 
                                     key=lambda x: x['total_return_pct'] / (abs(x['max_drawdown_pct']) + 1), 
                                     reverse=True)[:10]
        }
        
        comparison['rankings'] = rankings
        
        return comparison
    
    def _validate_job(self, job: OptimizationJob) -> bool:
        """Validate optimization job configuration."""
        # Check strategy exists
        if not strategy_registry.get_strategy_info(job.strategy_name):
            print_error(f"Strategy not found: {job.strategy_name}")
            return False
        
        # Check data
        if job.data.empty:
            print_error("Data is empty")
            return False
        
        required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in job.data.columns]
        if missing_columns:
            print_error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check parameter ranges
        if not job.parameter_ranges:
            print_error("No parameter ranges provided")
            return False
        
        # Check method
        if job.method not in ['grid_search', 'genetic_algorithm']:
            print_error(f"Invalid optimization method: {job.method}")
            return False
        
        return True
    
    def _run_grid_search(self, job: OptimizationJob) -> Dict[str, Any]:
        """Run grid search optimization."""
        optimizer = ParameterOptimizer(job.optimization_config)
        return optimizer.optimize_strategy(
            job.strategy_name, job.data, job.parameter_ranges, job.backtest_config
        )
    
    def _run_genetic_algorithm(self, job: OptimizationJob) -> Dict[str, Any]:
        """Run genetic algorithm optimization."""
        optimizer = GeneticOptimizer(job.genetic_config, job.optimization_config)
        return optimizer.optimize_strategy(
            job.strategy_name, job.data, job.parameter_ranges, job.backtest_config
        )
    
    def _generate_auto_parameter_ranges(self, strategy_name: str, intensity: str) -> List[ParameterRange]:
        """Generate automatic parameter ranges for a strategy."""
        strategy_info = strategy_registry.get_strategy_info(strategy_name)
        if not strategy_info:
            return []
        
        default_params = strategy_info.get('default_parameters', {})
        if not default_params:
            return []
        
        parameter_ranges = []
        
        # Get intensity multipliers
        intensity_config = {
            'light': {'range_multiplier': 0.5, 'step_divisor': 2},
            'medium': {'range_multiplier': 1.0, 'step_divisor': 1},
            'heavy': {'range_multiplier': 2.0, 'step_divisor': 0.5}
        }
        
        config = intensity_config.get(intensity, intensity_config['medium'])
        
        # Generate ranges for common parameters
        for param_name, default_value in default_params.items():
            if self._should_optimize_parameter(param_name, default_value):
                param_range = self._create_parameter_range(
                    param_name, default_value, config
                )
                if param_range:
                    parameter_ranges.append(param_range)
        
        return parameter_ranges
    
    def _should_optimize_parameter(self, param_name: str, value: Any) -> bool:
        """Determine if a parameter should be optimized."""
        # Skip string parameters and boolean parameters
        if isinstance(value, (str, bool)):
            return False
        
        # Skip parameters that are clearly not for optimization
        skip_params = {'position_size_pct', 'stop_loss_pct', 'take_profit_pct'}
        if param_name in skip_params:
            return False
        
        # Only optimize numeric parameters
        return isinstance(value, (int, float))
    
    def _create_parameter_range(self, param_name: str, default_value: Union[int, float], 
                               config: Dict[str, float]) -> Optional[ParameterRange]:
        """Create a parameter range around the default value."""
        try:
            if isinstance(default_value, int):
                # Integer parameter
                range_size = max(1, int(default_value * config['range_multiplier']))
                start = max(1, default_value - range_size)
                end = default_value + range_size
                step = max(1, int(range_size / 10 * config['step_divisor']))
                
                return ParameterRange(param_name, start, end, step)
            
            elif isinstance(default_value, float):
                # Float parameter
                if param_name.endswith('_pct') or param_name.endswith('_rate'):
                    # Percentage parameters
                    range_size = default_value * config['range_multiplier'] * 0.5
                    start = max(0.01, default_value - range_size)
                    end = min(1.0, default_value + range_size)
                    step = range_size / 5 * config['step_divisor']
                else:
                    # Regular float parameters
                    range_size = default_value * config['range_multiplier']
                    start = max(0.1, default_value - range_size)
                    end = default_value + range_size
                    step = range_size / 10 * config['step_divisor']
                
                return ParameterRange(param_name, start, end, step)
        
        except Exception as e:
            self.logger.warning(f"Could not create range for parameter {param_name}: {e}")
            return None
    
    def _get_intensity_configs(self, intensity: str) -> tuple:
        """Get optimization and genetic configs based on intensity."""
        if intensity == 'light':
            optimization_config = OptimizationConfig(
                max_workers=2,
                enable_walk_forward=False,
                enable_monte_carlo=False,
                min_trades=5
            )
            genetic_config = GeneticConfig(
                population_size=20,
                generations=10,
                mutation_rate=0.15
            )
        
        elif intensity == 'medium':
            optimization_config = OptimizationConfig(
                max_workers=4,
                enable_walk_forward=True,
                enable_monte_carlo=False,
                min_trades=10
            )
            genetic_config = GeneticConfig(
                population_size=30,
                generations=15,
                mutation_rate=0.1
            )
        
        else:  # heavy
            optimization_config = OptimizationConfig(
                max_workers=6,
                enable_walk_forward=True,
                enable_monte_carlo=True,
                monte_carlo_runs=50,
                min_trades=15
            )
            genetic_config = GeneticConfig(
                population_size=50,
                generations=25,
                mutation_rate=0.08
            )
        
        return optimization_config, genetic_config
    
    def _save_job_results(self, job_id: str, results: Dict[str, Any]) -> bool:
        """Save optimization results to file."""
        try:
            filepath = self.results_dir / f"{job_id}.json"
            
            # Prepare serializable data
            serializable_results = self._make_serializable(results)
            
            with open(filepath, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            return True
        
        except Exception as e:
            print_error(f"Failed to save job results for {job_id}: {e}")
            return False
    
    def _make_serializable(self, data: Any) -> Any:
        """Make data JSON serializable."""
        if isinstance(data, dict):
            return {k: self._make_serializable(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._make_serializable(item) for item in data]
        elif isinstance(data, (np.integer, np.floating)):
            return float(data)
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif hasattr(data, '__dict__'):
            # Convert objects to dictionaries
            return self._make_serializable(data.__dict__)
        else:
            return data
    
    def load_job_results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Load optimization results from file."""
        try:
            filepath = self.results_dir / f"{job_id}.json"
            
            if not filepath.exists():
                print_warning(f"Results file not found for job: {job_id}")
                return None
            
            with open(filepath, 'r') as f:
                results = json.load(f)
            
            # Store in memory
            self.completed_jobs[job_id] = results
            
            return results
        
        except Exception as e:
            print_error(f"Failed to load job results for {job_id}: {e}")
            return None
    
    def list_completed_jobs(self) -> List[Dict[str, Any]]:
        """List all completed optimization jobs."""
        jobs = []
        
        # Check files in results directory
        for filepath in self.results_dir.glob("*.json"):
            job_id = filepath.stem
            
            # Load if not in memory
            if job_id not in self.completed_jobs:
                self.load_job_results(job_id)
            
            if job_id in self.completed_jobs:
                result = self.completed_jobs[job_id]
                job_info = {
                    'job_id': job_id,
                    'strategy_name': result.get('strategy_name', ''),
                    'method': result.get('optimization_method', ''),
                    'description': result.get('job_description', ''),
                    'execution_time': result.get('execution_time', 0),
                    'best_sharpe': 0,
                    'best_return_pct': 0
                }
                
                # Extract best metrics
                best_result = result.get('best_result')
                if best_result and hasattr(best_result, 'metrics'):
                    job_info['best_sharpe'] = best_result.metrics.get('annualized_sharpe_ratio', 0)
                    job_info['best_return_pct'] = best_result.metrics.get('total_return_pct', 0)
                elif isinstance(best_result, dict) and 'metrics' in best_result:
                    job_info['best_sharpe'] = best_result['metrics'].get('annualized_sharpe_ratio', 0)
                    job_info['best_return_pct'] = best_result['metrics'].get('total_return_pct', 0)
                
                jobs.append(job_info)
        
        # Sort by execution time (newest first)
        jobs.sort(key=lambda x: x.get('execution_time', 0), reverse=True)
        
        return jobs
    
    def delete_job_results(self, job_id: str) -> bool:
        """Delete optimization results."""
        try:
            # Remove from memory
            if job_id in self.completed_jobs:
                del self.completed_jobs[job_id]
            
            # Remove file
            filepath = self.results_dir / f"{job_id}.json"
            if filepath.exists():
                filepath.unlink()
            
            print_success(f"Deleted job results: {job_id}")
            return True
        
        except Exception as e:
            print_error(f"Failed to delete job results for {job_id}: {e}")
            return False
    
    def generate_optimization_summary(self) -> str:
        """Generate a comprehensive summary of all optimization results."""
        jobs = self.list_completed_jobs()
        
        if not jobs:
            return "No optimization jobs found."
        
        report = []
        report.append("📈 OPTIMIZATION MANAGER SUMMARY")
        report.append("=" * 50)
        
        # Overview
        total_jobs = len(jobs)
        strategies = set(job['strategy_name'] for job in jobs)
        methods = set(job['method'] for job in jobs)
        
        report.append(f"Total Jobs: {total_jobs}")
        report.append(f"Strategies: {len(strategies)} ({', '.join(strategies)})")
        report.append(f"Methods: {len(methods)} ({', '.join(methods)})")
        report.append("")
        
        # Top performers
        jobs_with_metrics = [job for job in jobs if job['best_sharpe'] != 0]
        
        if jobs_with_metrics:
            report.append("🏆 TOP PERFORMERS (by Sharpe Ratio):")
            top_jobs = sorted(jobs_with_metrics, key=lambda x: x['best_sharpe'], reverse=True)[:10]
            
            report.append(f"{'Rank':<5} {'Job ID':<20} {'Strategy':<20} {'Method':<15} {'Sharpe':<8} {'Return%':<10}")
            report.append("-" * 85)
            
            for i, job in enumerate(top_jobs):
                report.append(f"{i+1:<5} {job['job_id'][:18]:<20} {job['strategy_name'][:18]:<20} "
                            f"{job['method'][:13]:<15} {job['best_sharpe']:<8.3f} {job['best_return_pct']:<10.2f}")
            
            report.append("")
        
        # Strategy performance
        if len(strategies) > 1:
            report.append("📊 STRATEGY PERFORMANCE:")
            strategy_stats = {}
            
            for job in jobs_with_metrics:
                strategy = job['strategy_name']
                if strategy not in strategy_stats:
                    strategy_stats[strategy] = []
                strategy_stats[strategy].append(job['best_sharpe'])
            
            for strategy, sharpes in strategy_stats.items():
                avg_sharpe = np.mean(sharpes)
                best_sharpe = max(sharpes)
                job_count = len(sharpes)
                report.append(f"  • {strategy}: Avg Sharpe = {avg_sharpe:.3f}, "
                            f"Best = {best_sharpe:.3f} ({job_count} jobs)")
            
            report.append("")
        
        # Method comparison
        if len(methods) > 1:
            report.append("⚙️ METHOD COMPARISON:")
            method_stats = {}
            
            for job in jobs_with_metrics:
                method = job['method']
                if method not in method_stats:
                    method_stats[method] = {'sharpes': [], 'times': []}
                method_stats[method]['sharpes'].append(job['best_sharpe'])
                method_stats[method]['times'].append(job['execution_time'])
            
            for method, stats in method_stats.items():
                avg_sharpe = np.mean(stats['sharpes'])
                avg_time = np.mean(stats['times'])
                job_count = len(stats['sharpes'])
                report.append(f"  • {method}: Avg Sharpe = {avg_sharpe:.3f}, "
                            f"Avg Time = {avg_time:.1f}s ({job_count} jobs)")
            
            report.append("")
        
        # Recent activity
        report.append("🕒 RECENT ACTIVITY (Last 10 jobs):")
        recent_jobs = jobs[:10]
        
        for job in recent_jobs:
            time_str = time.strftime('%Y-%m-%d %H:%M', time.localtime(job.get('execution_time', 0)))
            report.append(f"  • {time_str}: {job['strategy_name']} ({job['method']}) "
                        f"- Sharpe: {job['best_sharpe']:.3f}")
        
        return "\n".join(report)
    
    def cleanup_old_results(self, days: int = 30) -> int:
        """Clean up optimization results older than specified days."""
        cutoff_time = time.time() - (days * 24 * 3600)
        deleted_count = 0
        
        for filepath in self.results_dir.glob("*.json"):
            try:
                # Check file modification time
                if filepath.stat().st_mtime < cutoff_time:
                    job_id = filepath.stem
                    if self.delete_job_results(job_id):
                        deleted_count += 1
            except Exception as e:
                self.logger.warning(f"Error checking file {filepath}: {e}")
        
        print_info(f"Cleaned up {deleted_count} old optimization results")
        return deleted_count


# Convenience functions for common optimization tasks
def quick_optimize(strategy_name: str, data: pd.DataFrame, 
                  intensity: str = 'medium') -> Dict[str, Any]:
    """Quick optimization with auto-generated parameters."""
    manager = OptimizationManager()
    return manager.auto_optimize_strategy(strategy_name, data, 'grid_search', intensity)


def compare_strategies(strategy_names: List[str], data: pd.DataFrame,
                      intensity: str = 'medium') -> Dict[str, Any]:
    """Compare multiple strategies with optimization."""
    manager = OptimizationManager()
    
    jobs = []
    for strategy_name in strategy_names:
        job = OptimizationJob(
            strategy_name=strategy_name,
            data=data,
            parameter_ranges=manager._generate_auto_parameter_ranges(strategy_name, intensity),
            method='grid_search',
            description=f"Strategy comparison ({intensity})"
        )
        jobs.append(job)
    
    return manager.run_batch_optimization(jobs)


def optimize_with_both_methods(strategy_name: str, data: pd.DataFrame,
                              parameter_ranges: List[ParameterRange]) -> Dict[str, Any]:
    """Optimize using both grid search and genetic algorithm for comparison."""
    manager = OptimizationManager()
    
    jobs = [
        OptimizationJob(
            strategy_name=strategy_name,
            data=data,
            parameter_ranges=parameter_ranges,
            method='grid_search',
            description="Grid search optimization"
        ),
        OptimizationJob(
            strategy_name=strategy_name,
            data=data,
            parameter_ranges=parameter_ranges,
            method='genetic_algorithm',
            description="Genetic algorithm optimization"
        )
    ]
    
    return manager.run_batch_optimization(jobs)


# Execution Steps:
# 1. Place this file in src/optimization/optimization_manager.py
# 2. This provides a unified interface for all optimization tasks:
#    - Supports both grid search and genetic algorithm
#    - Auto-generates parameter ranges for any strategy
#    - Batch optimization across multiple strategies
#    - Results comparison and ranking
#    - Persistent storage and loading
#    - Comprehensive reporting
# 3. Usage examples:
#    from src.optimization.optimization_manager import OptimizationManager, quick_optimize
#    
#    # Quick auto-optimization
#    results = quick_optimize('MovingAverageCrossover', data, intensity='medium')
#    
#    # Compare multiple strategies
#    comparison = compare_strategies(['MovingAverageCrossover', 'RSIStrategy'], data)
#    
#    # Advanced usage
#    manager = OptimizationManager()
#    job = OptimizationJob(
#        strategy_name='BollingerBandsBreakout',
#        data=data,
#        parameter_ranges=[...],
#        method='genetic_algorithm'
#    )
#    results = manager.run_optimization(job)
#    
#    # View all results
#    summary = manager.generate_optimization_summary()
#    print(summary)
# 4. Provides production-ready optimization workflow
# 5. Ready for integration with reporting and visualization