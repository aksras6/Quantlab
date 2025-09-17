"""Demo script for Phase 2: Strategy Framework"""

import sys
import os
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.helpers import print_success, print_error, print_info, setup_logging
from src.data.downloader import DataDownloader
from src.strategies.strategy_registry import strategy_registry, create_strategy
from src.backtesting.engine import BacktestingEngine, BacktestConfig


def demo_strategy_framework():
    """Demonstrate the complete Phase 2 strategy framework."""
    
    print_info("🎯 Phase 2 Demo: Strategy Framework")
    print_info("=" * 60)
    
    # Set up logging
    setup_logging()
    
    try:
        # 1. Show available strategies
        print_info("\n1. 📊 Available Strategies:")
        print_info("-" * 30)
        strategy_registry.print_strategy_summary()
        
        # 2. Download some test data
        print_info("\n2. 📥 Downloading Test Data:")
        print_info("-" * 30)
        downloader = DataDownloader()
        
        # Download AAPL data for testing
        data = downloader.download_single_ticker('AAPL', '1d', period='1y')
        if data is None:
            print_error("Failed to download test data")
            return
        
        print_success(f"Downloaded {len(data)} days of AAPL data")
        
        # 3. Create and test different strategies
        print_info("\n3. 🧪 Testing Different Strategies:")
        print_info("-" * 30)
        
        strategies_to_test = [
            ('MovingAverageCrossover', {
                'fast_period': 10, 
                'slow_period': 20, 
                'position_size_pct': 0.95
            }),
            ('RSIStrategy', {
                'rsi_period': 14,
                'oversold_level': 30,
                'overbought_level': 70,
                'position_size_pct': 0.90
            }),
            ('BollingerBandsBreakout', {
                'bb_period': 20,
                'bb_std_dev': 2.0,
                'position_size_pct': 0.85
            })
        ]
        
        # Configure backtest
        config = BacktestConfig(
            initial_capital=100000,
            commission_pct=0.001,  # 0.1% commission
            slippage_pct=0.0005,   # 0.05% slippage
            max_position_size_pct=0.3,
            daily_loss_limit_pct=0.05
        )
        
        engine = BacktestingEngine(config)
        results = {}
        
        for strategy_name, parameters in strategies_to_test:
            print_info(f"\n   Testing {strategy_name}...")
            
            # Create strategy
            strategy = create_strategy(strategy_name, parameters)
            if strategy is None:
                print_error(f"Failed to create {strategy_name}")
                continue
            
            # Run backtest
            result = engine.run_backtest(strategy, data)
            if result:
                results[strategy_name] = result
                
                # Show key metrics
                total_return = result.get('total_return_pct', 0)
                win_rate = result.get('win_rate', 0)
                total_trades = result.get('total_trades', 0)
                max_dd = result.get('performance_metrics', {}).get('max_drawdown_pct', 0)
                sharpe = result.get('performance_metrics', {}).get('annualized_sharpe_ratio', 0)
                
                print(f"     ✓ Total Return: {total_return:.2f}%")
                print(f"     ✓ Win Rate: {win_rate:.1f}%")
                print(f"     ✓ Total Trades: {total_trades}")
                print(f"     ✓ Max Drawdown: {max_dd:.2f}%")
                print(f"     ✓ Sharpe Ratio: {sharpe:.2f}")
        
        # 4. Compare strategies
        print_info("\n4. 📈 Strategy Comparison:")
        print_info("-" * 30)
        
        if results:
            comparison_data = []
            for name, result in results.items():
                metrics = result.get('performance_metrics', {})
                comparison_data.append({
                    'Strategy': name,
                    'Total Return (%)': f"{result.get('total_return_pct', 0):.2f}",
                    'Win Rate (%)': f"{result.get('win_rate', 0):.1f}",
                    'Trades': result.get('total_trades', 0),
                    'Max DD (%)': f"{metrics.get('max_drawdown_pct', 0):.2f}",
                    'Sharpe': f"{metrics.get('annualized_sharpe_ratio', 0):.2f}",
                    'Volatility (%)': f"{metrics.get('annualized_volatility_pct', 0):.2f}"
                })
            
            # Print comparison table
            if comparison_data:
                headers = list(comparison_data[0].keys())
                print(f"\n{'Strategy':<25} {'Return':<10} {'Win Rate':<10} {'Trades':<8} {'Max DD':<10} {'Sharpe':<8} {'Vol':<8}")
                print("-" * 85)
                
                for data in comparison_data:
                    print(f"{data['Strategy']:<25} {data['Total Return (%)']:<10} {data['Win Rate (%)']:<10} "
                          f"{data['Trades']:<8} {data['Max DD (%)']:<10} {data['Sharpe']:<8} {data['Volatility (%)']:<8}")
        
        # 5. Show detailed analysis for best strategy
        print_info("\n5. 🔍 Detailed Analysis (Best Strategy):")
        print_info("-" * 30)
        
        if results:
            # Find best strategy by Sharpe ratio
            best_strategy = max(results.keys(), 
                              key=lambda x: results[x].get('performance_metrics', {}).get('annualized_sharpe_ratio', -999))
            
            best_result = results[best_strategy]
            metrics = best_result.get('performance_metrics', {})
            
            print_info(f"\nBest Strategy: {best_strategy}")
            print(f"Parameters: {best_result.get('strategy_parameters', {})}")
            print()
            
            # Return metrics
            print("📊 Return Metrics:")
            print(f"  • Total Return: {best_result.get('total_return_pct', 0):.2f}%")
            print(f"  • Annualized Return: {metrics.get('annualized_return_pct', 0):.2f}%")
            print(f"  • Average Daily Return: {metrics.get('avg_daily_return_pct', 0):.3f}%")
            
            # Risk metrics
            print("\n⚠️  Risk Metrics:")
            print(f"  • Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
            print(f"  • Volatility (Annual): {metrics.get('annualized_volatility_pct', 0):.2f}%")
            print(f"  • VaR (95%): {metrics.get('var_95_pct', 0):.2f}%")
            
            # Risk-adjusted metrics
            print("\n📈 Risk-Adjusted Metrics:")
            print(f"  • Sharpe Ratio: {metrics.get('annualized_sharpe_ratio', 0):.2f}")
            print(f"  • Sortino Ratio: {metrics.get('annualized_sortino_ratio', 0):.2f}")
            print(f"  • Calmar Ratio: {metrics.get('calmar_ratio', 0):.2f}")
            
            # Trade metrics
            print("\n🎯 Trade Metrics:")
            print(f"  • Total Trades: {best_result.get('total_trades', 0)}")
            print(f"  • Win Rate: {best_result.get('win_rate', 0):.1f}%")
            print(f"  • Avg Win: ${metrics.get('avg_win', 0):.2f}")
            print(f"  • Avg Loss: ${metrics.get('avg_loss', 0):.2f}")
            print(f"  • Profit Factor: {metrics.get('profit_factor', 0):.2f}")
            print(f"  • Max Consecutive Wins: {metrics.get('max_consecutive_wins', 0)}")
            print(f"  • Max Consecutive Losses: {metrics.get('max_consecutive_losses', 0)}")
        
        # 6. Strategy customization demo
        print_info("\n6. 🔧 Strategy Customization Demo:")
        print_info("-" * 30)
        
        # Show parameter recommendations
        strategy_name = 'MovingAverageCrossover'
        recommendations = strategy_registry.get_parameter_recommendations(strategy_name)
        
        if recommendations:
            print(f"\nParameter recommendations for {strategy_name}:")
            print(f"Default: {recommendations['default']}")
            print(f"Conservative: {recommendations['conservative']}")
            print(f"Aggressive: {recommendations['aggressive']}")
            
            print("\nParameter descriptions:")
            for param, desc in recommendations.get('description', {}).items():
                print(f"  • {param}: {desc}")
        
        # 7. Show framework capabilities
        print_info("\n7. 🚀 Framework Capabilities:")
        print_info("-" * 30)
        
        capabilities = [
            "✅ Multiple strategy types (Trend, Mean Reversion, Momentum)",
            "✅ Automatic strategy discovery and registration",
            "✅ Standardized strategy interface for consistency",
            "✅ Realistic backtesting with transaction costs",
            "✅ Comprehensive performance metrics (30+ indicators)",
            "✅ Risk management and position sizing",
            "✅ Trade tracking and analysis",
            "✅ Parameter validation and recommendations",
            "✅ Strategy comparison and ranking",
            "✅ Extensible framework for custom strategies"
        ]
        
        for capability in capabilities:
            print(f"  {capability}")
        
        print_success("\n🎉 Phase 2 Strategy Framework Demo Completed!")
        
        print_info("\n📋 Next Steps:")
        print("1. Experiment with different strategy parameters")
        print("2. Create custom strategies by inheriting from BaseStrategy")
        print("3. Proceed to Phase 3: Parameter Optimization")
        print("4. Use the framework to backtest your own strategies")
        
        print_info("\n💡 Quick Usage Examples:")
        print("""
# List all strategies
from src.strategies import list_strategies
strategies = list_strategies()

# Create a strategy
from src.strategies import create_strategy
strategy = create_strategy('MovingAverageCrossover', {
    'fast_period': 5, 'slow_period': 15
})

# Run backtest
from src.backtesting import BacktestingEngine
engine = BacktestingEngine()
results = engine.run_backtest(strategy, data)

# Get performance metrics
metrics = results['performance_metrics']
print(f"Sharpe Ratio: {metrics['annualized_sharpe_ratio']:.2f}")
        """)
        
    except Exception as e:
        print_error(f"Demo failed with error: {str(e)}")
        import traceback
        traceback.print_exc()


def quick_strategy_test():
    """Quick test of a single strategy for development."""
    print_info("⚡ Quick Strategy Test")
    print_info("=" * 30)
    
    try:
        # Download data
        downloader = DataDownloader()
        data = downloader.download_single_ticker('AAPL', '1d', period='6mo')
        
        if data is None:
            print_error("Failed to download data")
            return
        
        # Create strategy
        strategy = create_strategy('MovingAverageCrossover', {
            'fast_period': 10,
            'slow_period': 20
        })
        
        # Quick backtest
        config = BacktestConfig(initial_capital=10000, commission_pct=0.001)
        engine = BacktestingEngine(config)
        results = engine.run_backtest(strategy, data)
        
        if results:
            print_success(f"Return: {results['total_return_pct']:.2f}%, "
                         f"Trades: {results['total_trades']}, "
                         f"Win Rate: {results['win_rate']:.1f}%")
        
    except Exception as e:
        print_error(f"Quick test failed: {str(e)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        quick_strategy_test()
    else:
        demo_strategy_framework()


# Execution Steps for Phase 2:
# =============================
# 
# 1. ENSURE PHASE 1 IS COMPLETE:
#    - Data infrastructure should be working
#    - Historical data should be available
#
# 2. RUN THE DEMO:
#    python demo_phase2.py           # Full demo
#    python demo_phase2.py --quick   # Quick test
#
# 3. WHAT THE DEMO SHOWS:
#    - All available strategies and their capabilities
#    - Downloads test data and runs backtests
#    - Compares multiple strategies side-by-side
#    - Shows detailed performance analysis
#    - Demonstrates parameter customization
#    - Explains framework capabilities
#
# 4. KEY FEATURES DEMONSTRATED:
#    ✅ Strategy Registry - automatic discovery of all strategies
#    ✅ Multiple Strategy Types - MA, RSI, Bollinger Bands
#    ✅ Realistic Backtesting - transaction costs, slippage, risk management
#    ✅ Comprehensive Metrics - 30+ performance indicators
#    ✅ Strategy Comparison - side-by-side analysis
#    ✅ Parameter Validation - prevents invalid configurations
#    ✅ Extensible Framework - easy to add new strategies
#
# 5. USAGE PATTERNS:
#    - Create strategies with custom parameters
#    - Run backtests with realistic constraints
#    - Compare strategies objectively
#    - Analyze performance in detail
#    - Get parameter recommendations
#
# 6. READY FOR PHASE 3:
#    - Phase 2 provides the foundation for parameter optimization
#    - All strategies are now testable and comparable
#    - Performance metrics are comprehensive and reliable
#    - Framework is extensible for future enhancements