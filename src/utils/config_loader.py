"""
Configuration Loader Utility
CLV Prediction Project - Dissertation
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any
import logging

class ConfigLoader:
    """Load and manage project configuration"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration loader
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logging.info(f"Configuration loaded from {self.config_path}")
            return config
        except FileNotFoundError:
            logging.error(f"Configuration file not found: {self.config_path}")
            raise
        except yaml.YAMLError as e:
            logging.error(f"Error parsing configuration file: {e}")
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dots)
        
        Args:
            key: Configuration key (e.g., 'data.kaggle.dataset')
            default: Default value if key not found
        
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_all(self) -> Dict[str, Any]:
        """Get entire configuration dictionary"""
        return self.config
    
    def update(self, key: str, value: Any) -> None:
        """
        Update configuration value
        
        Args:
            key: Configuration key
            value: New value
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        logging.info(f"Configuration updated: {key} = {value}")

def setup_directories(config: ConfigLoader) -> None:
    """
    Create necessary project directories
    
    Args:
        config: Configuration loader instance
    """
    directories = [
        'data/raw',
        'data/processed',
        'data/simulated',
        'logs',
        'outputs/models',
        'outputs/reports',
        'outputs/visualizations'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logging.info("Project directories created successfully")

def setup_logging(config: ConfigLoader) -> None:
    """
    Setup logging configuration
    
    Args:
        config: Configuration loader instance
    """
    log_level = config.get('logging.level', 'INFO')
    log_format = config.get('logging.format', 
                           '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    log_file = config.get('logging.file', 'logs/clv_prediction.log')
    
    # Create logs directory if it doesn't exist
    Path('logs').mkdir(exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level),
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logging.info("Logging configured successfully")

if __name__ == "__main__":
    # Test configuration loader
    config = ConfigLoader()
    print("Project Name:", config.get('project.name'))
    print("Kaggle Dataset:", config.get('data.kaggle.dataset'))
    print("Target Improvement:", config.get('evaluation.target_improvement'))
    
    setup_logging(config)
    setup_directories(config)
