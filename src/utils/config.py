"""Configuration management utilities."""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Configuration manager for the algorithmic trading system."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration.
        
        Args:
            config_path: Path to the configuration file. If None, uses default.
        """
        if config_path is None:
            # Get the project root directory
            project_root = Path(__file__).parent.parent.parent
            config_path = project_root / "configs" / "settings.yaml"
        
        self.config_path = Path(config_path)
        self._config = self._load_config()
        self._ensure_directories()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Warning: Config file not found at {self.config_path}")
            return self._get_default_config()
        except yaml.YAMLError as e:
            print(f"Error parsing YAML config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration if file is missing."""
        return {
            'data': {
                'default_tickers': ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN'],
                'timeframes': ['1d', '1h', '30m', '15m', '5m'],
                'default_period': '2y'
            },
            'storage': {
                'data_dir': 'data',
                'raw_dir': 'data/raw',
                'processed_dir': 'data/processed',
                'parquet_dir': 'data/parquet',
                'compression': 'snappy'
            },
            'download': {
                'max_retries': 3,
                'retry_delay': 1,
                'batch_size': 10,
                'delay_between_requests': 0.1
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            },
            'validation': {
                'min_data_points': 50,
                'check_missing_data': True,
                'fill_missing_method': 'forward'
            }
        }
    
    def _ensure_directories(self):
        """Create necessary directories if they don't exist."""
        dirs_to_create = [
            self.get('storage.data_dir', 'data'),
            self.get('storage.raw_dir', 'data/raw'),
            self.get('storage.processed_dir', 'data/processed'),
            self.get('storage.parquet_dir', 'data/parquet'),
            'reports',
            'notebooks'
        ]
        
        for dir_path in dirs_to_create:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation (e.g., 'data.default_tickers')
            default: Default value if key is not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """Set configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the final key
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None):
        """Save current configuration to file.
        
        Args:
            path: Path to save to. If None, uses original config path.
        """
        save_path = path or self.config_path
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, default_flow_style=False, indent=2)
    
    def get_all(self) -> Dict[str, Any]:
        """Get all configuration as a dictionary."""
        return self._config.copy()


# Global configuration instance
config = Config()

# Execution Steps:
# 1. This file provides configuration management for the entire system
# 2. It automatically creates necessary directories when imported
# 3. Use: from src.utils.config import config
# 4. Access values: config.get('data.default_tickers')
# 5. Set values: config.set('data.new_setting', 'value')
# 6. Save changes: config.save()