"""Data processing and validation module."""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Union, Tuple
import logging
from pathlib import Path
import warnings

from ..utils.config import config
from ..utils.helpers import (
    print_success, print_warning, print_error, print_info,
    ensure_directory, calculate_file_size
)

warnings.filterwarnings('ignore', category=FutureWarning)


class DataProcessor:
    """Data processor for cleaning, validating, and transforming financial data."""
    
    def __init__(self):
        """Initialize the data processor."""
        self.logger = logging.getLogger(__name__)
        self.min_data_points = config.get('validation.min_data_points', 50)
        self.fill_method = config.get('validation.fill_missing_method', 'forward')
        self.check_missing = config.get('validation.check_missing_data', True)
        
        # Create processed data directory
        self.processed_dir = ensure_directory(config.get('storage.processed_dir', 'data/processed'))
        
        print_info("DataProcessor initialized successfully")
    
    def validate_data(self, df: pd.DataFrame, ticker: str = "Unknown") -> Tuple[bool, List[str]]:
        """Validate financial data quality.
        
        Args:
            df: DataFrame to validate
            ticker: Ticker symbol for reporting
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        # Check if DataFrame is empty
        if df.empty:
            issues.append("DataFrame is empty")
            return False, issues
        
        # Check minimum number of data points
        if len(df) < self.min_data_points:
            issues.append(f"Insufficient data points: {len(df)} < {self.min_data_points}")
        
        # Check required columns
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
        
        # Check for completely missing data
        if 'Close' in df.columns:
            null_close = df['Close'].isnull().sum()
            if null_close > len(df) * 0.5:  # More than 50% missing
                issues.append(f"Too many missing Close prices: {null_close}/{len(df)}")
        
        # Check for negative prices
        price_cols = ['Open', 'High', 'Low', 'Close']
        for col in price_cols:
            if col in df.columns:
                negative_count = (df[col] < 0).sum()
                if negative_count > 0:
                    issues.append(f"Found {negative_count} negative values in {col}")
        
        # Check for invalid OHLC relationships
        if all(col in df.columns for col in ['Open', 'High', 'Low', 'Close']):
            # High should be >= Open, Low, Close
            invalid_high = ((df['High'] < df['Open']) | 
                           (df['High'] < df['Low']) | 
                           (df['High'] < df['Close'])).sum()
            
            # Low should be <= Open, High, Close  
            invalid_low = ((df['Low'] > df['Open']) | 
                          (df['Low'] > df['High']) | 
                          (df['Low'] > df['Close'])).sum()
            
            if invalid_high > 0:
                issues.append(f"Found {invalid_high} invalid High prices (below other OHLC values)")
            
            if invalid_low > 0:
                issues.append(f"Found {invalid_low} invalid Low prices (above other OHLC values)")
        
        # Check for duplicate dates
        if 'Date' in df.columns:
            duplicate_dates = df['Date'].duplicated().sum()
            if duplicate_dates > 0:
                issues.append(f"Found {duplicate_dates} duplicate dates")
        
        # Check volume
        if 'Volume' in df.columns:
            negative_volume = (df['Volume'] < 0).sum()
            if negative_volume > 0:
                issues.append(f"Found {negative_volume} negative volume values")
        
        is_valid = len(issues) == 0
        
        if issues:
            self.logger.warning(f"Validation issues for {ticker}: {issues}")
        else:
            self.logger.info(f"Data validation passed for {ticker}")
        
        return is_valid, issues
    
    def clean_data(self, df: pd.DataFrame, ticker: str = "Unknown") -> pd.DataFrame:
        """Clean and standardize financial data.
        
        Args:
            df: DataFrame to clean
            ticker: Ticker symbol for reporting
            
        Returns:
            Cleaned DataFrame
        """
        if df.empty:
            return df
        
        cleaned_df = df.copy()
        self.logger.info(f"Cleaning data for {ticker}: {len(cleaned_df)} records")
        
        # Ensure Date column is datetime
        if 'Date' in cleaned_df.columns:
            cleaned_df['Date'] = pd.to_datetime(cleaned_df['Date'])
            cleaned_df = cleaned_df.sort_values('Date').reset_index(drop=True)
        
        # Remove duplicate dates (keep last)
        if 'Date' in cleaned_df.columns:
            before_dedup = len(cleaned_df)
            cleaned_df = cleaned_df.drop_duplicates(subset=['Date'], keep='last')
            after_dedup = len(cleaned_df)
            if before_dedup != after_dedup:
                self.logger.info(f"Removed {before_dedup - after_dedup} duplicate dates")
        
        # Handle missing values
        if self.check_missing:
            cleaned_df = self._handle_missing_values(cleaned_df, ticker)
        
        # Fix invalid OHLC relationships
        cleaned_df = self._fix_ohlc_relationships(cleaned_df, ticker)
        
        # Remove negative prices and volumes
        price_cols = ['Open', 'High', 'Low', 'Close', 'Adj_Close']
        for col in price_cols:
            if col in cleaned_df.columns:
                before_count = len(cleaned_df)
                cleaned_df = cleaned_df[cleaned_df[col] > 0]
                after_count = len(cleaned_df)
                if before_count != after_count:
                    self.logger.info(f"Removed {before_count - after_count} rows with negative {col}")
        
        # Handle negative volume
        if 'Volume' in cleaned_df.columns:
            cleaned_df.loc[cleaned_df['Volume'] < 0, 'Volume'] = 0
        
        # Add derived columns
        cleaned_df = self._add_derived_columns(cleaned_df)
        
        self.logger.info(f"Data cleaning completed for {ticker}: {len(cleaned_df)} records")
        return cleaned_df
    
    def _handle_missing_values(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Handle missing values in the data."""
        if df.empty:
            return df
        
        # Count missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        
        if total_missing == 0:
            return df
        
        self.logger.info(f"Handling {total_missing} missing values for {ticker}")
        
        # Fill missing values based on configuration
        if self.fill_method == 'forward':
            df_filled = df.fillna(method='ffill')
        elif self.fill_method == 'backward':
            df_filled = df.fillna(method='bfill')
        elif self.fill_method == 'interpolate':
            # Only interpolate numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df_filled = df.copy()
            df_filled[numeric_cols] = df_filled[numeric_cols].interpolate(method='linear')
        else:
            df_filled = df.copy()
        
        # For any remaining missing values, use forward fill
        df_filled = df_filled.fillna(method='ffill')
        
        # If still missing values at the beginning, use backward fill
        df_filled = df_filled.fillna(method='bfill')
        
        return df_filled
    
    def _fix_ohlc_relationships(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Fix invalid OHLC relationships."""
        if not all(col in df.columns for col in ['Open', 'High', 'Low', 'Close']):
            return df
        
        fixed_df = df.copy()
        fixes_made = 0
        
        # Ensure High is the maximum of OHLC
        max_prices = fixed_df[['Open', 'High', 'Low', 'Close']].max(axis=1)
        high_fixes = (fixed_df['High'] < max_prices).sum()
        if high_fixes > 0:
            fixed_df['High'] = np.maximum(fixed_df['High'], max_prices)
            fixes_made += high_fixes
        
        # Ensure Low is the minimum of OHLC
        min_prices = fixed_df[['Open', 'High', 'Low', 'Close']].min(axis=1)
        low_fixes = (fixed_df['Low'] > min_prices).sum()
        if low_fixes > 0:
            fixed_df['Low'] = np.minimum(fixed_df['Low'], min_prices)
            fixes_made += low_fixes
        
        if fixes_made > 0:
            self.logger.info(f"Fixed {fixes_made} OHLC relationship issues for {ticker}")
        
        return fixed_df
    
    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add useful derived columns."""
        if df.empty:
            return df
        
        derived_df = df.copy()
        
        # Price-based indicators
        if all(col in derived_df.columns for col in ['High', 'Low', 'Close']):
            # Typical Price
            derived_df['Typical_Price'] = (derived_df['High'] + derived_df['Low'] + derived_df['Close']) / 3
            
            # Price Range
            derived_df['Range'] = derived_df['High'] - derived_df['Low']
            
            # Range as percentage of close
            derived_df['Range_Pct'] = (derived_df['Range'] / derived_df['Close']) * 100
        
        # Returns
        if 'Close' in derived_df.columns:
            # Simple returns
            derived_df['Returns'] = derived_df['Close'].pct_change()
            
            # Log returns
            derived_df['Log_Returns'] = np.log(derived_df['Close'] / derived_df['Close'].shift(1))
        
        # Volume indicators
        if 'Volume' in derived_df.columns and 'Close' in derived_df.columns:
            # Volume-weighted average price approximation
            if 'Typical_Price' in derived_df.columns:
                derived_df['VWAP_Approx'] = (derived_df['Typical_Price'] * derived_df['Volume']).rolling(20).sum() / derived_df['Volume'].rolling(20).sum()
        
        return derived_df
    
    def calculate_technical_indicators(self, df: pd.DataFrame, 
                                     indicators: List[str] = None) -> pd.DataFrame:
        """Calculate basic technical indicators.
        
        Args:
            df: DataFrame with OHLCV data
            indicators: List of indicators to calculate (None for all)
            
        Returns:
            DataFrame with technical indicators added
        """
        if df.empty or 'Close' not in df.columns:
            return df
        
        if indicators is None:
            indicators = ['SMA_20', 'SMA_50', 'EMA_12', 'EMA_26', 'RSI_14', 'BB_20']
        
        result_df = df.copy()
        
        for indicator in indicators:
            if indicator.startswith('SMA_'):
                period = int(indicator.split('_')[1])
                result_df[indicator] = result_df['Close'].rolling(window=period).mean()
            
            elif indicator.startswith('EMA_'):
                period = int(indicator.split('_')[1])
                result_df[indicator] = result_df['Close'].ewm(span=period).mean()
            
            elif indicator.startswith('RSI_'):
                period = int(indicator.split('_')[1])
                result_df[indicator] = self._calculate_rsi(result_df['Close'], period)
            
            elif indicator.startswith('BB_'):
                period = int(indicator.split('_')[1])
                bb_upper, bb_middle, bb_lower = self._calculate_bollinger_bands(result_df['Close'], period)
                result_df[f'BB_Upper_{period}'] = bb_upper
                result_df[f'BB_Middle_{period}'] = bb_middle
                result_df[f'BB_Lower_{period}'] = bb_lower
        
        return result_df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, 
                                  std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands."""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    def process_and_save(self, df: pd.DataFrame, ticker: str, timeframe: str,
                        add_indicators: bool = True) -> Optional[str]:
        """Process data and save to processed directory.
        
        Args:
            df: Raw DataFrame
            ticker: Ticker symbol
            timeframe: Data timeframe
            add_indicators: Whether to add technical indicators
            
        Returns:
            Path to saved file or None if failed
        """
        try:
            # Validate data
            is_valid, issues = self.validate_data(df, ticker)
            if not is_valid:
                print_error(f"Data validation failed for {ticker}: {issues}")
                return None
            
            # Clean data
            cleaned_df = self.clean_data(df, ticker)
            
            if cleaned_df.empty:
                print_error(f"No data remaining after cleaning for {ticker}")
                return None
            
            # Add technical indicators if requested
            if add_indicators:
                processed_df = self.calculate_technical_indicators(cleaned_df)
            else:
                processed_df = cleaned_df
            
            # Create filename and save
            filename = f"{ticker.upper()}_{timeframe}_processed.parquet"
            filepath = self.processed_dir / filename
            
            processed_df.to_parquet(
                filepath,
                compression=config.get('storage.compression', 'snappy'),
                index=False
            )
            
            file_size = calculate_file_size(filepath)
            print_success(f"Processed and saved {ticker} data: {filename} ({file_size})")
            
            return str(filepath)
            
        except Exception as e:
            print_error(f"Error processing data for {ticker}: {str(e)}")
            self.logger.error(f"Processing error for {ticker}: {str(e)}")
            return None
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Get summary statistics for the data.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with summary statistics
        """
        if df.empty:
            return {}
        
        summary = {
            'total_records': len(df),
            'date_range': {},
            'price_stats': {},
            'volume_stats': {},
            'missing_data': {}
        }
        
        # Date range
        if 'Date' in df.columns:
            summary['date_range'] = {
                'start': df['Date'].min(),
                'end': df['Date'].max(),
                'trading_days': len(df)
            }
        
        # Price statistics
        if 'Close' in df.columns:
            summary['price_stats'] = {
                'min': df['Close'].min(),
                'max': df['Close'].max(),
                'mean': df['Close'].mean(),
                'std': df['Close'].std(),
                'current': df['Close'].iloc[-1] if not df.empty else None
            }
        
        # Volume statistics  
        if 'Volume' in df.columns:
            summary['volume_stats'] = {
                'min': df['Volume'].min(),
                'max': df['Volume'].max(),
                'mean': df['Volume'].mean(),
                'total': df['Volume'].sum()
            }
        
        # Missing data
        summary['missing_data'] = df.isnull().sum().to_dict()
        
        return summary


# Execution Steps:
# 1. Place this file in src/data/processor.py
# 2. Usage example:
#    from src.data.processor import DataProcessor
#    from src.data.downloader import DataDownloader
#    
#    # Download and process data
#    downloader = DataDownloader()
#    processor = DataProcessor()
#    
#    # Download raw data
#    df = downloader.download_single_ticker('AAPL', '1d', period='1y')
#    
#    # Process the data
#    processed_file = processor.process_and_save(df, 'AAPL', '1d')
#    
#    # Get data summary
#    summary = processor.get_data_summary(df)
#    print(summary)
# 3. Processed data is saved to data/processed/ directory
# 4. The processor handles data validation, cleaning, and technical indicators
# 5. Use validate_data() to check data quality before processing