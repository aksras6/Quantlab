"""Test script to verify optimization system works correctly."""

import sys
import os
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all optimization components can be imported."""
    print("Testing optimization system imports...")
    
    try:
        # Test core optimization imports
        from src.optimization.optimizer import ParameterOptimizer, ParameterRange, OptimizationConfig
        print("✓ Core optimizer imports successful")
        
        # Test genetic algorithm imports
        from src.optimization.genetic_optimizer import GeneticOptimizer, GeneticConfig
        print("✓ Genetic optimizer imports successful")
        
        # Test optimization manager imports
        from src.optimization.optimization_manager import OptimizationManager, OptimizationJob
        print("✓ Optimization manager imports successful")
        
        # Test convenience functions
        from src.optimization import quick_optimize, compare_strategies
        print("✓ Convenience function imports successful")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False


def test_parameter_range():
    """Test ParameterRange creation."""
    print("\nTesting ParameterRange creation...")
    
    try:
        from src.optimization.optimizer import ParameterRange
        
        # Test integer range
        int_range = ParameterRange('test_int', 1, 10, 1)
        print(f"✓ Integer range created: {len(int_range.values)} values")
        
        # Test float range
        float_range = ParameterRange('test_float', 0.1, 1.0, 0.1)
        print(f"✓ Float range created: {len(float_range.values)} values")
        
        # Test custom values
        custom_range = ParameterRange('test_custom', 0, 0, values=[1, 5, 10, 20])
        print(f"✓ Custom range created: {len(custom_range.values)} values")
        
        return True
        
    except Exception as e:
        print(f"✗ ParameterRange test failed: {e}")
        return False


def test_optimization_config():
    """Test OptimizationConfig creation."""
    print("\nTesting OptimizationConfig creation...")
    
    try:
        from src.optimization.optimizer import OptimizationConfig
        
        # Test default config
        default_config = OptimizationConfig()
        print("✓ Default OptimizationConfig created")
        
        # Test custom config
        custom_config = OptimizationConfig(
            max_workers=2,
            primary_metric='annualized_sharpe_ratio',
            enable_walk_forward=False
        )
        print("✓ Custom OptimizationConfig created")
        
        return True
        
    except Exception as e:
        print(f"✗ OptimizationConfig test failed: {e}")
        return False


def test_genetic_config():
    """Test GeneticConfig creation."""
    print("\nTesting GeneticConfig creation...")
    
    try:
        from src.optimization.genetic_optimizer import GeneticConfig
        
        # Test default config
        default_config = GeneticConfig()
        print("✓ Default GeneticConfig created")
        
        # Test custom config
        custom_config = GeneticConfig(
            population_size=20,
            generations=10,
            mutation_rate=0.15
        )
        print("✓ Custom GeneticConfig created")
        
        return True
        
    except Exception as e:
        print(f"✗ GeneticConfig test failed: {e}")
        return False


def test_optimization_job():
    """Test OptimizationJob creation."""
    print("\nTesting OptimizationJob creation...")
    
    try:
        from src.optimization.optimization_manager import OptimizationJob
        from src.optimization.optimizer import ParameterRange
        import pandas as pd
        
        # Create dummy data
        dummy_data = pd.DataFrame({
            'Date': pd.date_range('2023-01-01', periods=100),
            'Open': [100] * 100,
            'High': [101] * 100,
            'Low': [99] * 100,
            'Close': [100] * 100,
            'Volume': [1000] * 100,
            'Ticker': ['TEST'] * 100
        })
        
        # Create parameter ranges
        ranges = [ParameterRange('fast_period', 5, 15, 2)]
        
        # Create optimization job
        job = OptimizationJob(
            strategy_name='MovingAverageCrossover',
            data=dummy_data,
            parameter_ranges=ranges,
            method='grid_search',
            description="Test job"
        )
        
        print("✓ OptimizationJob created successfully")
        return True
        
    except Exception as e:
        print(f"✗ OptimizationJob test failed: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("🧪 Running Optimization System Tests")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_parameter_range,
        test_optimization_config,
        test_genetic_config,
        test_optimization_job
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Optimization system is working correctly.")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)


# How to use this test script:
# 1. Save this as test_optimization.py in your project root
# 2. Run: python test_optimization.py
# 3. It will test all the optimization components
# 4. If any imports fail, it will show you exactly what's wrong
# 5. All tests should pass if the optimization system is set up correctly