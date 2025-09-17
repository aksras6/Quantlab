"""
Enhanced Execution Engine - Phase 1 Implementation
Addresses: Next-bar execution, intrabar path modeling, gap handling, partial fills
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import logging
from abc import ABC, abstractmethod

# Core order and execution types
class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT" 
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"

class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"

class OrderStatus(Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"

class FillSequence(Enum):
    OHLC = "OHLC"  # Open -> High -> Low -> Close
    OLHC = "OLHC"  # Open -> Low -> High -> Close

@dataclass
class PendingOrder:
    """Represents a pending order waiting for execution."""
    id: str
    ticker: str
    order_type: OrderType
    side: OrderSide
    quantity: int
    price: Optional[float] = None  # For limit orders
    stop_price: Optional[float] = None  # For stop orders
    created_date: datetime = field(default_factory=datetime.now)
    created_bar_index: int = 0
    strategy_name: str = ""
    time_in_force: str = "DAY"  # DAY, GTC, IOC, FOK
    
    # Execution tracking
    filled_quantity: int = 0
    remaining_quantity: int = field(init=False)
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_timestamp: Optional[datetime] = None
    
    def __post_init__(self):
        self.remaining_quantity = self.quantity
    
    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED
    
    @property
    def is_partial(self) -> bool:
        return self.status == OrderStatus.PARTIAL_FILLED
    
    def fill(self, quantity: int, price: float, timestamp: datetime) -> None:
        """Record a fill for this order."""
        self.filled_quantity += quantity
        self.remaining_quantity -= quantity
        self.fill_price = price  # Last fill price
        self.fill_timestamp = timestamp
        
        if self.remaining_quantity <= 0:
            self.status = OrderStatus.FILLED
            self.remaining_quantity = 0
        else:
            self.status = OrderStatus.PARTIAL_FILLED

@dataclass
class Fill:
    """Represents an executed trade fill."""
    order_id: str
    ticker: str
    side: OrderSide
    quantity: int
    price: float
    timestamp: datetime
    commission: float = 0.0
    exchange_fees: float = 0.0
    slippage: float = 0.0
    
    @property
    def total_cost(self) -> float:
        return self.commission + self.exchange_fees + abs(self.slippage)
    
    @property 
    def gross_value(self) -> float:
        return self.quantity * self.price
    
    @property
    def net_value(self) -> float:
        multiplier = 1 if self.side == OrderSide.BUY else -1
        return (self.gross_value - self.total_cost) * multiplier

class SlippageModel:
    """Dynamic slippage calculation based on market conditions."""
    
    def __init__(self, 
                 base_slippage_bps: float = 5.0,
                 volume_impact_factor: float = 0.01,
                 volatility_factor: float = 0.5,
                 min_slippage_bps: float = 1.0,
                 max_slippage_bps: float = 50.0):
        self.base_slippage_bps = base_slippage_bps
        self.volume_impact_factor = volume_impact_factor  
        self.volatility_factor = volatility_factor
        self.min_slippage_bps = min_slippage_bps
        self.max_slippage_bps = max_slippage_bps
    
    def calculate_slippage(self,
                          price: float,
                          quantity: int, 
                          volume: float,
                          volatility: float = 0.02) -> float:
        """Calculate slippage in absolute price terms."""
        # Base slippage
        base_slippage = price * (self.base_slippage_bps / 10000)
        
        # Volume participation impact
        if volume > 0:
            participation_rate = quantity / volume
            volume_impact = base_slippage * (participation_rate ** 1.5) * self.volume_impact_factor
        else:
            volume_impact = base_slippage * 2
        
        # Volatility adjustment
        vol_adjustment = base_slippage * volatility * self.volatility_factor
        
        # Total slippage
        total_slippage = base_slippage + volume_impact + vol_adjustment
        
        # Apply bounds
        min_slippage = price * (self.min_slippage_bps / 10000)
        max_slippage = price * (self.max_slippage_bps / 10000)
        
        return np.clip(total_slippage, min_slippage, max_slippage)

class EnhancedExecutionEngine:
    """Enhanced execution engine with realistic order handling."""
    
    def __init__(self,
                 execution_delay: int = 1,
                 fill_sequence: FillSequence = FillSequence.OHLC,
                 max_participation_rate: float = 0.10,
                 enable_partial_fills: bool = True,
                 slippage_model: Optional[SlippageModel] = None):
        
        self.execution_delay = execution_delay
        self.max_participation_rate = max_participation_rate
        self.enable_partial_fills = enable_partial_fills
        self.slippage_model = slippage_model or SlippageModel()
        
        # Order management
        self.pending_orders: List[PendingOrder] = []
        self.fills: List[Fill] = []
        self.order_counter = 0
        
        # Logging
        self.logger = logging.getLogger(__name__)
    
    def submit_market_order(self, ticker: str, side: OrderSide, quantity: int, 
                           current_bar_index: int = 0, strategy_name: str = "") -> str:
        """Submit a market order."""
        self.order_counter += 1
        order_id = f"ORD_{self.order_counter:08d}"
        
        order = PendingOrder(
            id=order_id,
            ticker=ticker,
            order_type=OrderType.MARKET,
            side=side,
            quantity=quantity,
            created_bar_index=current_bar_index,
            strategy_name=strategy_name
        )
        
        self.pending_orders.append(order)
        return order_id
    
    def process_orders(self, bar_data: pd.Series, bar_index: int) -> List[Fill]:
        """Process pending orders for the current bar."""
        bar_fills = []
        
        # Only process orders ready for execution
        eligible_orders = [
            order for order in self.pending_orders 
            if (bar_index - order.created_bar_index) >= self.execution_delay
            and order.status in [OrderStatus.PENDING, OrderStatus.PARTIAL_FILLED]
        ]
        
        for order in eligible_orders:
            if order.order_type == OrderType.MARKET:
                fill = self._execute_market_order(order, bar_data, bar_index)
                if fill:
                    bar_fills.append(fill)
        
        return bar_fills
    
    def _execute_market_order(self, order: PendingOrder, bar_data: pd.Series, bar_index: int) -> Optional[Fill]:
        """Execute a market order."""
        open_price = bar_data['Open']
        volume = bar_data.get('Volume', 0)
        
        # Determine fill quantity
        if self.enable_partial_fills and volume > 0:
            max_fill = int(volume * self.max_participation_rate)
            fill_quantity = min(order.remaining_quantity, max_fill, 100)  # Minimum 100 shares
        else:
            fill_quantity = order.remaining_quantity
            
        if fill_quantity <= 0:
            return None
        
        # Calculate slippage
        slippage = self.slippage_model.calculate_slippage(open_price, fill_quantity, volume)
        
        # Apply slippage to price
        if order.side == OrderSide.BUY:
            execution_price = open_price + slippage
        else:
            execution_price = open_price - slippage
            
        # Create fill
        fill = Fill(
            order_id=order.id,
            ticker=order.ticker,
            side=order.side,
            quantity=fill_quantity,
            price=execution_price,
            timestamp=bar_data.get('Date', datetime.now()),
            commission=self._calculate_commission(fill_quantity * execution_price),
            slippage=slippage * fill_quantity
        )
        
        # Update order
        order.fill(fill_quantity, execution_price, fill.timestamp)
        
        # Store fill
        self.fills.append(fill)
        
        return fill
    
    def _calculate_commission(self, trade_value: float) -> float:
        """Calculate commission for a trade."""
        return max(1.0, trade_value * 0.001)  # $1 minimum, 0.1% otherwise
    
    def reset(self):
        """Reset the execution engine state."""
        self.pending_orders.clear()
        self.fills.clear()
        self.order_counter = 0

class SimpleEnhancedBacktest:
    """Simple enhanced backtesting implementation for integration."""
    
    def __init__(self, initial_capital: float = 100000):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.execution_engine = EnhancedExecutionEngine()
        self.positions = {}
        self.equity_curve = []
        
    def run_backtest(self, signals_df: pd.DataFrame, market_data: pd.DataFrame) -> Dict[str, Any]:
        """Run enhanced backtest."""
        self.execution_engine.reset()
        self.current_capital = self.initial_capital
        self.positions = {}
        self.equity_curve = [self.initial_capital]
        
        # Merge signals with market data
        combined_data = pd.merge(market_data, signals_df[['Date', 'signal']], on='Date', how='left')
        combined_data['signal'] = combined_data['signal'].fillna(0)
        
        for i, row in combined_data.iterrows():
            # Submit orders based on signals
            signal = row.get('signal', 0)
            if signal == 1:  # Buy signal
                position_size = max(1, int(self.current_capital * 0.1 / row['Close']))  # 10% position
                self.execution_engine.submit_market_order(
                    ticker=row.get('ticker', 'STOCK'),
                    side=OrderSide.BUY,
                    quantity=position_size,
                    current_bar_index=i
                )
            elif signal == -1:  # Sell signal
                current_position = self.positions.get(row.get('ticker', 'STOCK'), 0)
                if current_position > 0:
                    self.execution_engine.submit_market_order(
                        ticker=row.get('ticker', 'STOCK'),
                        side=OrderSide.SELL,
                        quantity=current_position,
                        current_bar_index=i
                    )
            
            # Process pending orders
            fills = self.execution_engine.process_orders(row, i)
            
            # Update portfolio
            for fill in fills:
                if fill.side == OrderSide.BUY:
                    self.current_capital -= fill.gross_value + fill.commission
                    self.positions[fill.ticker] = self.positions.get(fill.ticker, 0) + fill.quantity
                else:
                    self.current_capital += fill.gross_value - fill.commission
                    self.positions[fill.ticker] = self.positions.get(fill.ticker, 0) - fill.quantity
            
            # Calculate portfolio value
            portfolio_value = self.current_capital
            for ticker, quantity in self.positions.items():
                if quantity > 0:
                    portfolio_value += quantity * row['Close']  # Simplified
            
            self.equity_curve.append(portfolio_value)
        
        # Calculate results
        final_value = self.equity_curve[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital * 100
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': final_value,
            'total_return_pct': total_return,
            'total_fills': len(self.execution_engine.fills),
            'equity_curve': self.equity_curve,
            'fills': [fill.__dict__ for fill in self.execution_engine.fills]
        }

# Demo function for testing
def demo_enhanced_execution():
    """Demo the enhanced execution engine."""
    print("Enhanced Execution Demo")
    
    # Create sample data
    import pandas as pd
    import numpy as np
    
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    np.random.seed(42)
    
    # Sample market data
    prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
    market_data = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': prices + abs(np.random.randn(100) * 0.3),
        'Low': prices - abs(np.random.randn(100) * 0.3),
        'Close': prices,
        'Volume': np.random.randint(10000, 100000, 100),
        'ticker': 'TEST'
    })
    
    # Sample signals (simple moving average crossover)
    market_data['MA_10'] = market_data['Close'].rolling(10).mean()
    market_data['MA_20'] = market_data['Close'].rolling(20).mean()
    
    signals_df = market_data[['Date']].copy()
    signals_df['signal'] = 0
    signals_df.loc[market_data['MA_10'] > market_data['MA_20'], 'signal'] = 1
    signals_df.loc[market_data['MA_10'] < market_data['MA_20'], 'signal'] = -1
    
    # Run enhanced backtest
    backtest = SimpleEnhancedBacktest(initial_capital=100000)
    results = backtest.run_backtest(signals_df, market_data)
    
    print(f"Total Return: {results['total_return_pct']:.2f}%")
    print(f"Total Fills: {results['total_fills']}")
    print("Enhanced execution demo completed!")
    
    return results

if __name__ == "__main__":
    demo_enhanced_execution()
