

import os
import logging
import zipfile
from pathlib import Path
from typing import List
import pandas as pd

class KaggleDataAcquisition:
    """Download and extract Kaggle datasets"""
    
    def __init__(self, dataset_name: str, download_path: str):
        """
        Initialize data acquisition
        
        Args:
            dataset_name: Kaggle dataset identifier (e.g., 'olistbr/brazilian-ecommerce')
            download_path: Local path to download dataset
        """
        self.dataset_name = dataset_name
        self.download_path = Path(download_path)
        self.download_path.mkdir(parents=True, exist_ok=True)
        
        # Check Kaggle API credentials
        self._check_kaggle_credentials()
    
    def _check_kaggle_credentials(self) -> None:
        """Check if Kaggle API credentials are configured"""
        kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
        
        if not kaggle_json.exists():
            logging.error(
                "Kaggle API credentials not found. Please follow these steps:\n"
                "1. Go to https://www.kaggle.com/account\n"
                "2. Click 'Create New API Token'\n"
                "3. Move the downloaded kaggle.json to ~/.kaggle/\n"
                "4. Run: chmod 600 ~/.kaggle/kaggle.json"
            )
            raise FileNotFoundError("Kaggle credentials not configured")
        
        logging.info("Kaggle API credentials found")
    
    def download_dataset(self, force: bool = False) -> Path:
        """
        Download dataset from Kaggle
        
        Args:
            force: Force re-download even if files exist
        
        Returns:
            Path to downloaded dataset directory
        """
        try:
            # Import kaggle here to avoid import errors if not configured
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            # Initialize and authenticate
            api = KaggleApi()
            api.authenticate()
            
            logging.info(f"Downloading dataset: {self.dataset_name}")
            
            # Check if already downloaded
            if not force and self._dataset_exists():
                logging.info("Dataset already exists. Skipping download.")
                return self.download_path
            
            # Download dataset
            api.dataset_download_files(
                self.dataset_name,
                path=self.download_path,
                unzip=True
            )
            
            logging.info(f"Dataset downloaded successfully to {self.download_path}")
            return self.download_path
            
        except Exception as e:
            logging.error(f"Error downloading dataset: {str(e)}")
            raise
    
    def _dataset_exists(self) -> bool:
        """Check if dataset files already exist"""
        expected_files = [
            'olist_customers_dataset.csv',
            'olist_orders_dataset.csv',
            'olist_order_items_dataset.csv'
        ]
        
        return all((self.download_path / f).exists() for f in expected_files)
    
    def verify_dataset(self, expected_files: List[str]) -> bool:
        """
        Verify all expected files are present
        
        Args:
            expected_files: List of expected filenames
        
        Returns:
            True if all files present, False otherwise
        """
        missing_files = []
        
        for filename in expected_files:
            filepath = self.download_path / filename
            if not filepath.exists():
                missing_files.append(filename)
                logging.warning(f"Missing file: {filename}")
        
        if missing_files:
            logging.error(f"Missing {len(missing_files)} files: {missing_files}")
            return False
        
        logging.info(f"All {len(expected_files)} expected files verified")
        return True
    
    def get_dataset_info(self) -> dict:
        """
        Get basic information about downloaded dataset
        
        Returns:
            Dictionary with dataset information
        """
        info = {
            'dataset_name': self.dataset_name,
            'download_path': str(self.download_path),
            'files': [],
            'total_size_mb': 0
        }
        
        # List all CSV files
        for csv_file in self.download_path.glob('*.csv'):
            file_size_mb = csv_file.stat().st_size / (1024 * 1024)
            
            # Try to read file info
            try:
                df = pd.read_csv(csv_file, nrows=5)
                file_info = {
                    'name': csv_file.name,
                    'size_mb': round(file_size_mb, 2),
                    'rows': len(pd.read_csv(csv_file)),
                    'columns': len(df.columns),
                    'column_names': list(df.columns)
                }
            except Exception as e:
                file_info = {
                    'name': csv_file.name,
                    'size_mb': round(file_size_mb, 2),
                    'error': str(e)
                }
            
            info['files'].append(file_info)
            info['total_size_mb'] += file_size_mb
        
        info['total_size_mb'] = round(info['total_size_mb'], 2)
        info['total_files'] = len(info['files'])
        
        return info
    
    def print_dataset_summary(self) -> None:
        """Print summary of downloaded dataset"""
        info = self.get_dataset_info()
        
        print("\n" + "="*70)
        print("OLIST BRAZILIAN E-COMMERCE DATASET SUMMARY")
        print("="*70)
        print(f"Dataset: {info['dataset_name']}")
        print(f"Location: {info['download_path']}")
        print(f"Total Files: {info['total_files']}")
        print(f"Total Size: {info['total_size_mb']} MB")
        print("\nFiles:")
        print("-"*70)
        
        for file_info in info['files']:
            print(f"\n {file_info['name']}")
            if 'error' not in file_info:
                print(f"   Size: {file_info['size_mb']} MB")
                print(f"   Rows: {file_info['rows']:,}")
                print(f"   Columns: {file_info['columns']}")
            else:
                print(f"   Error: {file_info['error']}")
        
        print("\n" + "="*70 + "\n")


def main():
    """Main execution function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Configuration
    dataset_name = "olistbr/brazilian-ecommerce"
    download_path = "data/raw"
    
    # Initialize acquisition
    acquirer = KaggleDataAcquisition(dataset_name, download_path)
    
    # Download dataset
    print("\n Starting Olist Dataset Acquisition...")
    dataset_path = acquirer.download_dataset(force=False)
    
    # Verify files
    expected_files = [
        'olist_customers_dataset.csv',
        'olist_orders_dataset.csv',
        'olist_order_items_dataset.csv',
        'olist_order_payments_dataset.csv',
        'olist_order_reviews_dataset.csv',
        'olist_products_dataset.csv',
        'olist_sellers_dataset.csv',
        'olist_geolocation_dataset.csv',
        'product_category_name_translation.csv'
    ]
    
    if acquirer.verify_dataset(expected_files):
        print("\n Dataset verification successful!")
    else:
        print("\n Some files are missing!")
    
    # Print summary
    acquirer.print_dataset_summary()
    
    print(" Data acquisition complete!")


if __name__ == "__main__":
    main()
