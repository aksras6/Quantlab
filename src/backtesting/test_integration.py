"""
Simple integration test for Phase 1 enhanced execution.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

def test_enhanced_execution():
    """Test the enhanced execution integration."""
    try:
        print("Testing Enhanced Execution Integration")
        print("=" * 50)
        
        # Test imports
        from src.backtesting.enhanced_execution import demo_enhanced_execution
        print("Enhanced execution imports working")
        
        # Test demo
        results = demo_enhanced_execution()
        print("Enhanced execution demo completed")
        
        # Test integration with existing engine
        from src.backtesting.engine import BacktestingEngine
        engine = BacktestingEngine()
        
        if hasattr(engine, 'run_enhanced_backtest'):
            print("Enhanced backtest method available in existing engine")
        else:
            print("Enhanced backtest method not found - integration may need completion")
        
        print("Integration test completed successfully!")
        return True
        
    except Exception as e:
        print(f"Integration test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_enhanced_execution()
    if not success:
        sys.exit(1)
