"""Helper utilities for the algorithmic trading system."""

import logging
import pandas as pd
import numpy as np
from typing import List, Optional, Union, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import colorama
from colorama import Fore, Back, Style

# Initialize colorama for colored output
colorama.init()


def setup_logging(level: str = "INFO", format_str: Optional[str] = None) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        format_str: Custom format string
        
    Returns:
        Configured logger instance
    """
    if format_str is None:
        format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_str,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('algotrading.log')
        ]
    )
    
    return logging.getLogger(__name__)


def validate_tickers(tickers: List[str]) -> List[str]:
    """Validate and clean ticker symbols.
    
    Args:
        tickers: List of ticker symbols
        
    Returns:
        List of validated ticker symbols
    """
    validated = []
    for ticker in tickers:
        # Clean and validate ticker
        clean_ticker = ticker.strip().upper()
        if clean_ticker and len(clean_ticker) <= 10:  # Reasonable ticker length
            validated.append(clean_ticker)
        else:
            print(f"{Fore.YELLOW}Warning: Skipping invalid ticker '{ticker}'{Style.RESET_ALL}")
    
    return validated


def validate_date_range(start_date: Optional[str] = None, 
                       end_date: Optional[str] = None,
                       period: Optional[str] = None) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Validate and parse date range.
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        period: Period string (e.g., '1y', '6m', '3mo')
        
    Returns:
        Tuple of (start_datetime, end_datetime)
    """
    start_dt = None
    end_dt = None
    
    if start_date:
        try:
            start_dt = pd.to_datetime(start_date)
        except Exception as e:
            print(f"{Fore.RED}Error parsing start_date '{start_date}': {e}{Style.RESET_ALL}")
            return None, None
    
    if end_date:
        try:
            end_dt = pd.to_datetime(end_date)
        except Exception as e:
            print(f"{Fore.RED}Error parsing end_date '{end_date}': {e}{Style.RESET_ALL}")
            return None, None
    
    # Validate date order
    if start_dt and end_dt and start_dt >= end_dt:
        print(f"{Fore.RED}Error: start_date must be before end_date{Style.RESET_ALL}")
        return None, None
    
    return start_dt, end_dt


def validate_timeframes(timeframes: List[str]) -> List[str]:
    """Validate timeframe strings.
    
    Args:
        timeframes: List of timeframe strings
        
    Returns:
        List of validated timeframes
    """
    valid_timeframes = ['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', 
                       '1d', '5d', '1wk', '1mo', '3mo']
    
    validated = []
    for tf in timeframes:
        if tf in valid_timeframes:
            validated.append(tf)
        else:
            print(f"{Fore.YELLOW}Warning: Invalid timeframe '{tf}'. "
                  f"Valid options: {valid_timeframes}{Style.RESET_ALL}")
    
    return validated


def create_filename(ticker: str, timeframe: str, start_date: Optional[datetime] = None, 
                   end_date: Optional[datetime] = None, extension: str = "parquet") -> str:
    """Create standardized filename for data files.
    
    Args:
        ticker: Stock ticker symbol
        timeframe: Data timeframe
        start_date: Start date
        end_date: End date
        extension: File extension
        
    Returns:
        Standardized filename
    """
    filename_parts = [ticker.upper(), timeframe]
    
    if start_date:
        filename_parts.append(start_date.strftime("%Y%m%d"))
    
    if end_date:
        filename_parts.append(end_date.strftime("%Y%m%d"))
    
    filename = "_".join(filename_parts) + f".{extension}"
    return filename


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if necessary.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def format_number(value: float, precision: int = 2) -> str:
    """Format number with appropriate precision and commas.
    
    Args:
        value: Number to format
        precision: Decimal precision
        
    Returns:
        Formatted string
    """
    return f"{value:,.{precision}f}"


def format_percentage(value: float, precision: int = 2) -> str:
    """Format value as percentage.
    
    Args:
        value: Value to format (0.1 = 10%)
        precision: Decimal precision
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.{precision}f}%"


def print_progress(current: int, total: int, prefix: str = "Progress") -> None:
    """Print progress bar.
    
    Args:
        current: Current iteration
        total: Total iterations
        prefix: Prefix text
    """
    percent = (current / total) * 100
    bar_length = 50
    filled_length = int(bar_length * current // total)
    
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    
    print(f'\r{prefix}: |{bar}| {percent:.1f}% ({current}/{total})', end='', flush=True)
    
    if current == total:
        print()  # New line when complete


def print_success(message: str) -> None:
    """Print success message in green."""
    print(f"{Fore.GREEN}✓ {message}{Style.RESET_ALL}")


def print_warning(message: str) -> None:
    """Print warning message in yellow."""
    print(f"{Fore.YELLOW}⚠ {message}{Style.RESET_ALL}")


def print_error(message: str) -> None:
    """Print error message in red."""
    print(f"{Fore.RED}✗ {message}{Style.RESET_ALL}")


def print_info(message: str) -> None:
    """Print info message in blue."""
    print(f"{Fore.BLUE}ℹ {message}{Style.RESET_ALL}")


def calculate_file_size(file_path: Union[str, Path]) -> str:
    """Calculate and format file size.
    
    Args:
        file_path: Path to file
        
    Returns:
        Formatted file size string
    """
    path_obj = Path(file_path)
    if not path_obj.exists():
        return "0 B"
    
    size = path_obj.stat().st_size
    
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    
    return f"{size:.1f} TB"


def get_market_hours() -> Tuple[int, int]:
    """Get market hours (Eastern Time).
    
    Returns:
        Tuple of (market_open_hour, market_close_hour) in 24-hour format
    """
    return 9, 16  # 9:30 AM to 4:00 PM ET (simplified)


def is_market_day(date: datetime) -> bool:
    """Check if date is a market trading day.
    
    Args:
        date: Date to check
        
    Returns:
        True if market day, False otherwise
    """
    # Simple check: Monday = 0, Sunday = 6
    return date.weekday() < 5  # Monday to Friday


# Execution Steps:
# 1. This file provides utility functions used throughout the system
# 2. Import specific functions as needed: from src.utils.helpers import validate_tickers
# 3. Or import all: from src.utils import helpers
# 4. The colored output functions help with user-friendly console messages
# 5. Date and ticker validation ensure data quality from the start