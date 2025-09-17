"""Advanced visualization components for trading strategy analysis."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
import json
import logging
from datetime import datetime
import base64
from io import BytesIO

# Handle imports carefully
try:
    from ..utils.helpers import format_number, format_percentage
except ImportError:
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from utils.helpers import format_number, format_percentage


class ChartGenerator:
    """
    Advanced chart generator for trading strategy visualizations.
    
    Creates interactive charts using Plotly.js for:
    - Equity curves with benchmark comparison
    - Performance heat maps
    - Risk-return scatter plots
    - Drawdown underwater charts
    - Trade distribution analysis
    - Parameter optimization surfaces
    - Correlation matrices
    - Rolling performance metrics
    """
    
    def __init__(self):
        """Initialize chart generator."""
        self.logger = logging.getLogger(__name__)
        self.chart_colors = {
            'primary': '#3498db',
            'secondary': '#e74c3c', 
            'success': '#27ae60',
            'warning': '#f39c12',
            'info': '#9b59b6',
            'light': '#ecf0f1',
            'dark': '#2c3e50'
        }
    
    def create_equity_curve_chart(self, equity_data: List[float], 
                                 benchmark_data: Optional[List[float]] = None,
                                 dates: Optional[List[str]] = None,
                                 title: str = "Portfolio Equity Curve") -> str:
        """
        Create an interactive equity curve chart.
        
        Args:
            equity_data: Portfolio values over time
            benchmark_data: Benchmark values for comparison (optional)
            dates: Date labels for x-axis
            title: Chart title
            
        Returns:
            JavaScript code for Plotly chart
        """
        if not equity_data:
            return ""
        
        # Prepare x-axis data
        if dates is None:
            x_data = list(range(len(equity_data)))
            x_title = "Trading Days"
        else:
            x_data = dates
            x_title = "Date"
        
        # Calculate returns for secondary y-axis
        returns = [0]  # First return is 0
        for i in range(1, len(equity_data)):
            if equity_data[i-1] != 0:
                ret = (equity_data[i] - equity_data[i-1]) / equity_data[i-1] * 100
                returns.append(ret)
            else:
                returns.append(0)
        
        traces = []
        
        # Main equity curve
        traces.append({
            'x': x_data,
            'y': equity_data,
            'type': 'scatter',
            'mode': 'lines',
            'name': 'Strategy',
            'line': {'color': self.chart_colors['primary'], 'width': 3},
            'yaxis': 'y'
        })
        
        # Benchmark if provided
        if benchmark_data and len(benchmark_data) == len(equity_data):
            traces.append({
                'x': x_data,
                'y': benchmark_data,
                'type': 'scatter',
                'mode': 'lines',
                'name': 'Benchmark',
                'line': {'color': self.chart_colors['secondary'], 'width': 2, 'dash': 'dot'},
                'yaxis': 'y'
            })
        
        # Daily returns on secondary axis
        traces.append({
            'x': x_data,
            'y': returns,
            'type': 'scatter',
            'mode': 'markers',
            'name': 'Daily Returns',
            'marker': {
                'color': [self.chart_colors['success'] if r >= 0 else self.chart_colors['secondary'] for r in returns],
                'size': 4,
                'opacity': 0.6
            },
            'yaxis': 'y2',
            'visible': 'legendonly'  # Hidden by default
        })
        
        layout = {
            'title': {'text': title, 'x': 0.5, 'font': {'size': 18}},
            'xaxis': {'title': x_title},
            'yaxis': {
                'title': 'Portfolio Value ($)',
                'side': 'left'
            },
            'yaxis2': {
                'title': 'Daily Returns (%)',
                'side': 'right',
                'overlaying': 'y'
            },
            'hovermode': 'x unified',
            'legend': {'x': 0.02, 'y': 0.98},
            'template': 'plotly_white'
        }
        
        return f"""
        var equityData = {json.dumps(traces)};
        var equityLayout = {json.dumps(layout)};
        Plotly.newPlot('equityChart', equityData, equityLayout);
        """
    
    def create_drawdown_chart(self, drawdown_data: List[float],
                             dates: Optional[List[str]] = None,
                             title: str = "Underwater Equity Curve") -> str:
        """
        Create a drawdown underwater chart.
        
        Args:
            drawdown_data: Drawdown values (typically negative)
            dates: Date labels
            title: Chart title
            
        Returns:
            JavaScript code for Plotly chart
        """
        if not drawdown_data:
            return ""
        
        x_data = dates if dates else list(range(len(drawdown_data)))
        drawdown_pct = [d * 100 for d in drawdown_data]  # Convert to percentage
        
        trace = {
            'x': x_data,
            'y': drawdown_pct,
            'type': 'scatter',
            'mode': 'lines',
            'fill': 'tonexty',
            'name': 'Drawdown',
            'line': {'color': self.chart_colors['secondary'], 'width': 2},
            'fillcolor': f"rgba(231, 76, 60, 0.3)"
        }
        
        layout = {
            'title': {'text': title, 'x': 0.5},
            'xaxis': {'title': 'Date' if dates else 'Trading Days'},
            'yaxis': {'title': 'Drawdown (%)', 'range': [min(drawdown_pct) * 1.1, 5]},
            'hovermode': 'x',
            'template': 'plotly_white',
            'shapes': [{
                'type': 'line',
                'x0': x_data[0],
                'x1': x_data[-1],
                'y0': 0,
                'y1': 0,
                'line': {'color': 'black', 'width': 1, 'dash': 'dot'}
            }]
        }
        
        return f"""
        var drawdownData = [{json.dumps(trace)}];
        var drawdownLayout = {json.dumps(layout)};
        Plotly.newPlot('drawdownChart', drawdownData, drawdownLayout);
        """
    
    def create_returns_distribution_chart(self, returns_data: List[float],
                                         title: str = "Returns Distribution") -> str:
        """
        Create a returns distribution histogram with normal distribution overlay.
        
        Args:
            returns_data: Daily returns data
            title: Chart title
            
        Returns:
            JavaScript code for Plotly chart
        """
        if not returns_data:
            return ""
        
        # Filter out infinite and NaN values
        clean_returns = [r * 100 for r in returns_data if np.isfinite(r)]
        
        if not clean_returns:
            return ""
        
        # Calculate statistics
        mean_return = np.mean(clean_returns)
        std_return = np.std(clean_returns)
        
        # Create normal distribution overlay
        x_normal = np.linspace(min(clean_returns), max(clean_returns), 100)
        y_normal = [np.exp(-0.5 * ((x - mean_return) / std_return) ** 2) / (std_return * np.sqrt(2 * np.pi)) for x in x_normal]
        
        traces = [
            {
                'x': clean_returns,
                'type': 'histogram',
                'nbinsx': 50,
                'name': 'Actual Returns',
                'marker': {'color': self.chart_colors['primary'], 'opacity': 0.7},
                'yaxis': 'y',
                'histnorm': 'probability density'
            },
            {
                'x': x_normal.tolist(),
                'y': y_normal,
                'type': 'scatter',
                'mode': 'lines',
                'name': 'Normal Distribution',
                'line': {'color': self.chart_colors['secondary'], 'width': 3},
                'yaxis': 'y'
            }
        ]
        
        layout = {
            'title': {'text': title, 'x': 0.5},
            'xaxis': {'title': 'Daily Returns (%)'},
            'yaxis': {'title': 'Probability Density'},
            'template': 'plotly_white',
            'annotations': [{
                'text': f'Mean: {mean_return:.2f}%<br>Std: {std_return:.2f}%',
                'x': 0.75,
                'y': 0.95,
                'xref': 'paper',
                'yref': 'paper',
                'bgcolor': 'rgba(255,255,255,0.8)',
                'bordercolor': self.chart_colors['dark'],
                'borderwidth': 1
            }]
        }
        
        return f"""
        var returnsData = {json.dumps(traces)};
        var returnsLayout = {json.dumps(layout)};
        Plotly.newPlot('returnsChart', returnsData, returnsLayout);
        """