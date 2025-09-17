# src/reporting/__init__.py
"""Advanced reporting and visualization package for the algorithmic trading system."""

from .generator import ReportGenerator
# from .visualizations import ChartGenerator, DashboardGenerator
from .visualizations import ChartGenerator

# __all__ = [
#     'ReportGenerator',
#     'ChartGenerator', 
#     'DashboardGenerator'
# ]

__all__ = [
    'ReportGenerator',
    'ChartGenerator'
]