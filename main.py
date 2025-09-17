"""Main script for the Algorithmic Trading System - Phase 1: Data Infrastructure"""

import sys
import os
from pathlib import Path
from typing import List, Optional
import argparse
import logging

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.config import config
from src.utils.helpers import setup_logging, print_success, print_error, print_info
from src.data.downloader import DataDownloader
from src.data.processor import DataProcessor


def main():
    """Main function to run the data infrastructure system."""
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Algorithmic Trading System - Data Infrastructure')
    parser.add_argument('--tickers', nargs='+', 
                       help='List of ticker symbols (e.g., AAPL MSFT GOOGL)')
    parser.add_argument('--timeframes', nargs='+', 
                       help='List of timeframes (e.g., 1d 1h 30m)')
    parser.add_argument('--period', type=str, default='2y',
                       help='Period for data download (e.g., 1y, 6mo, 3mo)')
    parser.add_argument('--start-date', type=str,
                       help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str,
                       help='End date (YYYY-MM-DD)')
    parser.add_argument('--update', action='store_true',
                       help='Update existing data with recent data')
    parser.add_argument('--process', action='store_true',
                       help='Process downloaded data (clean and add indicators)')
    parser.add_argument('--summary', action='store_true',
                       help='Show data summary')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(level=args.log_level)
    logger = logging.getLogger(__name__)
    
    print_info("🚀 Algorithmic Trading System - Phase 1: Data Infrastructure")
    print_info("=" * 60)
    
    try:
        # Initialize components
        downloader = DataDownloader()
        processor = DataProcessor()
        
        # Get tickers and timeframes
        tickers = args.tickers or config.get('data.default_tickers', ['AAPL', 'MSFT', 'GOOGL'])
        timeframes = args.timeframes or config.get('data.timeframes', ['1d', '1h'])
        
        print_info(f"Tickers: {tickers}")
        print_info(f"Timeframes: {timeframes}")
        
        if args.update:
            # Update existing data
            print_info("Updating existing data...")
            results = downloader.update_data(tickers=tickers, timeframes=timeframes)
            
        else:
            # Download new data
            print_info("Downloading data...")
            results = downloader.download_multiple_tickers(
                tickers=tickers,
                timeframes=timeframes,
                start_date=args.start_date,
                end_date=args.end_date,
                period=args.period
            )
        
        if not results:
            print_error("No data was downloaded")
            return 1
        
        # Process data if requested
        if args.process:
            print_info("\nProcessing downloaded data...")
            processed_count = 0
            
            for ticker, timeframe_data in results.items():
                for timeframe, df in timeframe_data.items():
                    processed_file = processor.process_and_save(df, ticker, timeframe)
                    if processed_file:
                        processed_count += 1
            
            print_success(f"Processed {processed_count} datasets")
        
        # Show summary if requested
        if args.summary:
            print_info("\nData Summary:")
            print_info("-" * 40)
            
            for ticker, timeframe_data in results.items():
                for timeframe, df in timeframe_data.items():
                    summary = processor.get_data_summary(df)
                    
                    print_info(f"\n{ticker} ({timeframe}):")
                    if summary.get('total_records'):
                        print(f"  Records: {summary['total_records']:,}")
                    
                    if summary.get('date_range'):
                        dr = summary['date_range']
                        print(f"  Date Range: {dr.get('start', 'N/A')} to {dr.get('end', 'N/A')}")
                        print(f"  Trading Days: {dr.get('trading_days', 'N/A')}")
                    
                    if summary.get('price_stats'):
                        ps = summary['price_stats']
                        print(f"  Price Range: ${ps.get('min', 0):.2f} - ${ps.get('max', 0):.2f}")
                        print(f"  Current Price: ${ps.get('current', 0):.2f}")
                    
                    if summary.get('volume_stats'):
                        vs = summary['volume_stats']
                        print(f"  Avg Volume: {vs.get('mean', 0):,.0f}")
        
        # Show available data
        print_info("\nAvailable Data Files:")
        print_info("-" * 40)
        available_data = downloader.get_available_data()
        
        for timeframe, files in available_data.items():
            print_info(f"\n{timeframe}:")
            for filename in sorted(files):
                file_path = Path(config.get('storage.parquet_dir', 'data/parquet')) / f"{filename}.parquet"
                if file_path.exists():
                    file_size = file_path.stat().st_size
                    size_str = f"{file_size/1024/1024:.1f} MB" if file_size > 1024*1024 else f"{file_size/1024:.1f} KB"
                    print(f"  ✓ {filename} ({size_str})")
        
        print_success("\n🎉 Data infrastructure setup completed successfully!")
        print_info("\nNext Steps:")
        print("1. Review the downloaded data files in data/parquet/")
        print("2. Run with --process flag to clean and add technical indicators")
        print("3. Proceed to Phase 2: Strategy Framework development")
        
        return 0
        
    except KeyboardInterrupt:
        print_error("\nOperation cancelled by user")
        return 1
        
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        print_error(f"Unexpected error: {str(e)}")
        return 1


def demo_usage():
    """Demonstrate basic usage of the data infrastructure."""
    print_info("🎯 Demo: Basic Data Infrastructure Usage")
    print_info("=" * 50)
    
    try:
        # Initialize components
        downloader = DataDownloader()
        processor = DataProcessor()
        
        # Demo 1: Download single ticker
        print_info("\n1. Downloading single ticker (AAPL, 1 year daily data)...")
        df = downloader.download_single_ticker('AAPL', '1d', period='1y')
        
        if df is not None:
            print_success(f"Downloaded {len(df)} records for AAPL")
            
            # Process the data
            processed_file = processor.process_and_save(df, 'AAPL', '1d')
            if processed_file:
                print_success("Data processed and saved successfully")
        
        # Demo 2: Download multiple tickers
        print_info("\n2. Downloading multiple tickers (MSFT, GOOGL - daily data)...")
        tickers = ['MSFT', 'GOOGL']
        timeframes = ['1d']
        
        results = downloader.download_multiple_tickers(
            tickers=tickers,
            timeframes=timeframes,
            period='6mo'
        )
        
        if results:
            total_records = sum(len(df) for ticker_data in results.values() 
                              for df in ticker_data.values())
            print_success(f"Downloaded {total_records} total records")
        
        # Demo 3: Show data summary
        print_info("\n3. Data Summary:")
        for ticker, timeframe_data in results.items():
            for timeframe, df in timeframe_data.items():
                summary = processor.get_data_summary(df)
                print(f"\n{ticker} ({timeframe}): {summary.get('total_records', 0)} records")
                if summary.get('price_stats'):
                    ps = summary['price_stats']
                    print(f"  Current Price: ${ps.get('current', 0):.2f}")
        
        print_success("\n🎉 Demo completed successfully!")
        
    except Exception as e:
        print_error(f"Demo failed: {str(e)}")


if __name__ == "__main__":
    # Check if --demo flag is passed
    if len(sys.argv) > 1 and '--demo' in sys.argv:
        demo_usage()
    else:
        sys.exit(main())


# Execution Steps for Phase 1:
# =================================
# 
# 1. CREATE PROJECT STRUCTURE:
#    mkdir algotrading_system
#    cd algotrading_system
#    mkdir -p data/{raw,processed,parquet} src/{data,utils} configs reports notebooks
#    touch src/__init__.py src/data/__init__.py src/utils/__init__.py
#
# 2. INSTALL DEPENDENCIES:
#    pip install -r requirements.txt
#
# 3. BASIC USAGE EXAMPLES:
#    
#    # Download default tickers with daily data for 2 years
#    python main.py
#    
#    # Download specific tickers and timeframes
#    python main.py --tickers AAPL MSFT TSLA --timeframes 1d 1h --period 1y
#    
#    # Download with specific date range
#    python main.py --tickers AAPL --start-date 2023-01-01 --end-date 2024-01-01
#    
#    # Download and process data (adds technical indicators)
#    python main.py --tickers AAPL MSFT --process
#    
#    # Update existing data with recent data
#    python main.py --update
#    
#    # Show data summary
#    python main.py --summary
#    
#    # Run demo to see basic functionality
#    python main.py --demo
#
# 4. PROGRAMMATIC USAGE:
#    from src.data.downloader import DataDownloader
#    from src.data.processor import DataProcessor
#    
#    # Initialize
#    downloader = DataDownloader()
#    processor = DataProcessor()
#    
#    # Download data
#    df = downloader.download_single_ticker('AAPL', '1d', period='1y')
#    
#    # Process data
#    processed_file = processor.process_and_save(df, 'AAPL', '1d')
#    
#    # Load existing data
#    loaded_df = downloader.load_data('AAPL', '1d')
#
# 5. CONFIGURATION:
#    - Edit configs/settings.yaml to change default tickers, timeframes, etc.
#    - Data is stored in parquet format for fast access
#    - Both individual and combined files are created
#    - Automatic data validation and cleaning
#
# 6. OUTPUT FILES:
#    data/parquet/AAPL_1d_YYYYMMDD_YYYYMMDD.parquet  (individual files)
#    data/parquet/ALL_TICKERS_1d_YYYYMMDD_YYYYMMDD.parquet  (combined files)
#    data/processed/AAPL_1d_processed.parquet  (processed with indicators)
#
# 7. FEATURES:
#    ✅ Multiple data sources (Yahoo Finance)
#    ✅ Multiple timeframes (1m, 5m, 15m, 30m, 1h, 1d, etc.)
#    ✅ Configurable date ranges
#    ✅ Data validation and cleaning
#    ✅ Technical indicators (SMA, EMA, RSI, Bollinger Bands)
#    ✅ Parquet storage for fast access
#    ✅ Progress bars and colored output
#    ✅ Error handling and retries
#    ✅ Logging and configuration management
#    ✅ Data summary and statistics