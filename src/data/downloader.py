"""Data downloading module for fetching financial data from various sources."""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Union, Tuple
from datetime import datetime, timedelta
import time
import logging
from pathlib import Path
import warnings
from tqdm import tqdm

from ..utils.config import config
from ..utils.helpers import (
    validate_tickers, validate_timeframes, validate_date_range,
    create_filename, ensure_directory, print_success, print_warning, 
    print_error, print_info, calculate_file_size
)

warnings.filterwarnings('ignore', category=FutureWarning)


class DataDownloader:
    """Financial data downloader with support for multiple tickers and timeframes."""
    
    def __init__(self):
        """Initialize the data downloader."""
        self.logger = logging.getLogger(__name__)
        self.max_retries = config.get('download.max_retries', 3)
        self.retry_delay = config.get('download.retry_delay', 1)
        self.request_delay = config.get('download.delay_between_requests', 0.1)
        self.batch_size = config.get('download.batch_size', 10)
        
        # Create data directories
        self.raw_dir = ensure_directory(config.get('storage.raw_dir', 'data/raw'))
        self.parquet_dir = ensure_directory(config.get('storage.parquet_dir', 'data/parquet'))
        
        print_info("DataDownloader initialized successfully")
    
    def download_single_ticker(self, ticker: str, timeframe: str = "1d", 
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None,
                             period: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Download data for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            timeframe: Data timeframe (1m, 5m, 15m, 30m, 1h, 1d, etc.)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            period: Period string (1y, 6mo, etc.) - alternative to start/end dates
            
        Returns:
            DataFrame with OHLCV data or None if failed
        """
        try:
            # Create yfinance ticker object
            ticker_obj = yf.Ticker(ticker)
            
            # Prepare download parameters
            download_params = {'interval': timeframe}
            
            if start_date and end_date:
                start_dt, end_dt = validate_date_range(start_date, end_date)
                if start_dt is None or end_dt is None:
                    return None
                download_params.update({'start': start_dt, 'end': end_dt})
            elif period:
                download_params['period'] = period
            else:
                # Use default period from config
                download_params['period'] = config.get('data.default_period', '2y')
            
            # Attempt download with retries
            for attempt in range(self.max_retries):
                try:
                    self.logger.info(f"Downloading {ticker} ({timeframe}) - Attempt {attempt + 1}")
                    
                    df = ticker_obj.history(**download_params)
                    
                    if df.empty:
                        self.logger.warning(f"No data returned for {ticker}")
                        return None
                    
                    # Add metadata
                    df.attrs['ticker'] = ticker
                    df.attrs['timeframe'] = timeframe
                    df.attrs['download_time'] = datetime.now()
                    
                    # Standardize column names
                    df.columns = df.columns.str.title()
                    if 'Adj Close' in df.columns:
                        df = df.rename(columns={'Adj Close': 'Adj_Close'})
                    
                    # Reset index to make Date a column
                    df = df.reset_index()
                    
                    # Add ticker column
                    df['Ticker'] = ticker
                    
                    self.logger.info(f"Successfully downloaded {len(df)} records for {ticker}")
                    return df
                    
                except Exception as e:
                    self.logger.warning(f"Attempt {attempt + 1} failed for {ticker}: {str(e)}")
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                    else:
                        self.logger.error(f"All attempts failed for {ticker}")
                        return None
            
        except Exception as e:
            self.logger.error(f"Error downloading {ticker}: {str(e)}")
            return None
    
    def download_multiple_tickers(self, tickers: List[str], timeframes: List[str],
                                start_date: Optional[str] = None,
                                end_date: Optional[str] = None,
                                period: Optional[str] = None,
                                save_individual: bool = True,
                                save_combined: bool = True) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Download data for multiple tickers and timeframes.
        
        Args:
            tickers: List of ticker symbols
            timeframes: List of timeframes
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            period: Period string (alternative to start/end dates)
            save_individual: Save individual ticker files
            save_combined: Save combined files by timeframe
            
        Returns:
            Dictionary with structure {ticker: {timeframe: DataFrame}}
        """
        # Validate inputs
        tickers = validate_tickers(tickers)
        timeframes = validate_timeframes(timeframes)
        
        if not tickers:
            print_error("No valid tickers provided")
            return {}
        
        if not timeframes:
            print_error("No valid timeframes provided")
            return {}
        
        print_info(f"Starting download for {len(tickers)} tickers and {len(timeframes)} timeframes")
        
        results = {}
        total_downloads = len(tickers) * len(timeframes)
        current_download = 0
        
        # Progress bar
        pbar = tqdm(total=total_downloads, desc="Downloading data", unit="downloads")
        
        for timeframe in timeframes:
            combined_data = []
            
            for ticker in tickers:
                current_download += 1
                pbar.set_description(f"Downloading {ticker} ({timeframe})")
                
                # Download data
                df = self.download_single_ticker(
                    ticker=ticker,
                    timeframe=timeframe,
                    start_date=start_date,
                    end_date=end_date,
                    period=period
                )
                
                if df is not None:
                    # Store in results
                    if ticker not in results:
                        results[ticker] = {}
                    results[ticker][timeframe] = df
                    
                    # Add to combined data
                    combined_data.append(df)
                    
                    # Save individual file if requested
                    if save_individual:
                        self._save_individual_file(df, ticker, timeframe, start_date, end_date)
                
                # Rate limiting
                time.sleep(self.request_delay)
                pbar.update(1)
            
            # Save combined file for this timeframe
            if save_combined and combined_data:
                self._save_combined_file(combined_data, timeframe, start_date, end_date)
        
        pbar.close()
        
        # Print summary
        successful_downloads = sum(len(timeframe_data) for timeframe_data in results.values())
        print_success(f"Download completed: {successful_downloads}/{total_downloads} successful")
        
        return results
    
    def _save_individual_file(self, df: pd.DataFrame, ticker: str, timeframe: str,
                            start_date: Optional[str] = None, end_date: Optional[str] = None):
        """Save individual ticker data to parquet file."""
        try:
            # Create filename
            start_dt = pd.to_datetime(start_date) if start_date else None
            end_dt = pd.to_datetime(end_date) if end_date else None
            filename = create_filename(ticker, timeframe, start_dt, end_dt, "parquet")
            
            # Save to parquet
            filepath = self.parquet_dir / filename
            df.to_parquet(
                filepath,
                compression=config.get('storage.compression', 'snappy'),
                index=False
            )
            
            file_size = calculate_file_size(filepath)
            self.logger.info(f"Saved {ticker} data to {filename} ({file_size})")
            
        except Exception as e:
            print_error(f"Failed to save {ticker} data: {str(e)}")
    
    def _save_combined_file(self, data_list: List[pd.DataFrame], timeframe: str,
                          start_date: Optional[str] = None, end_date: Optional[str] = None):
        """Save combined data for all tickers in a timeframe."""
        try:
            if not data_list:
                return
            
            # Combine all dataframes
            combined_df = pd.concat(data_list, ignore_index=True)
            
            # Sort by date and ticker
            combined_df = combined_df.sort_values(['Date', 'Ticker']).reset_index(drop=True)
            
            # Create filename
            start_dt = pd.to_datetime(start_date) if start_date else None
            end_dt = pd.to_datetime(end_date) if end_date else None
            filename = create_filename("ALL_TICKERS", timeframe, start_dt, end_dt, "parquet")
            
            # Save to parquet
            filepath = self.parquet_dir / filename
            combined_df.to_parquet(
                filepath,
                compression=config.get('storage.compression', 'snappy'),
                index=False
            )
            
            file_size = calculate_file_size(filepath)
            print_success(f"Saved combined data for {timeframe}: {filename} ({file_size})")
            
        except Exception as e:
            print_error(f"Failed to save combined data for {timeframe}: {str(e)}")
    
    def get_available_data(self) -> Dict[str, List[str]]:
        """Get list of available data files.
        
        Returns:
            Dictionary with timeframes as keys and list of available files as values
        """
        available_data = {}
        
        if not self.parquet_dir.exists():
            return available_data
        
        for file_path in self.parquet_dir.glob("*.parquet"):
            filename = file_path.stem
            parts = filename.split("_")
            
            if len(parts) >= 2:
                timeframe = parts[1]
                if timeframe not in available_data:
                    available_data[timeframe] = []
                available_data[timeframe].append(filename)
        
        return available_data
    
    def load_data(self, ticker: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load data from parquet file.
        
        Args:
            ticker: Ticker symbol
            timeframe: Data timeframe
            
        Returns:
            DataFrame with data or None if not found
        """
        try:
            # Find matching file
            pattern = f"{ticker.upper()}_{timeframe}_*.parquet"
            matching_files = list(self.parquet_dir.glob(pattern))
            
            if not matching_files:
                self.logger.warning(f"No data found for {ticker} ({timeframe})")
                return None
            
            # Load the most recent file (if multiple exist)
            latest_file = max(matching_files, key=lambda x: x.stat().st_mtime)
            
            df = pd.read_parquet(latest_file)
            self.logger.info(f"Loaded {len(df)} records for {ticker} ({timeframe})")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data for {ticker} ({timeframe}): {str(e)}")
            return None
    
    def update_data(self, tickers: Optional[List[str]] = None, 
                   timeframes: Optional[List[str]] = None,
                   days_back: int = 7) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Update existing data with recent data.
        
        Args:
            tickers: List of tickers to update (None for all available)
            timeframes: List of timeframes to update (None for all available)  
            days_back: Number of days to look back for updates
            
        Returns:
            Dictionary with updated data
        """
        if tickers is None:
            # Get tickers from existing data
            available_data = self.get_available_data()
            tickers = []
            for files in available_data.values():
                for filename in files:
                    ticker = filename.split('_')[0]
                    if ticker != 'ALL' and ticker not in tickers:
                        tickers.append(ticker)
        
        if timeframes is None:
            available_data = self.get_available_data()
            timeframes = list(available_data.keys())
        
        # Calculate start date for update
        start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        end_date = datetime.now().strftime('%Y-%m-%d')
        
        print_info(f"Updating data from {start_date} to {end_date}")
        
        return self.download_multiple_tickers(
            tickers=tickers,
            timeframes=timeframes,
            start_date=start_date,
            end_date=end_date
        )


# Execution Steps:
# 1. Install required packages: pip install -r requirements.txt
# 2. Create the folder structure as defined in the plan
# 3. Place this file in src/data/downloader.py
# 4. Create the config file in configs/settings.yaml
# 5. Usage example:
#    from src.data.downloader import DataDownloader
#    downloader = DataDownloader()
#    
#    # Download single ticker
#    df = downloader.download_single_ticker('AAPL', '1d', period='1y')
#    
#    # Download multiple tickers
#    tickers = ['AAPL', 'MSFT', 'GOOGL']
#    timeframes = ['1d', '1h']
#    data = downloader.download_multiple_tickers(tickers, timeframes, period='2y')
#    
#    # Update existing data
#    updated_data = downloader.update_data(days_back=7)
#    
#    # Load existing data
#    df = downloader.load_data('AAPL', '1d')
# 6. Data is automatically saved as parquet files in data/parquet/ directory
# 7. Both individual ticker files and combined files are created
# 8. Progress bars and colored output show download status