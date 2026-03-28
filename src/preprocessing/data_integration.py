

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple
from datetime import datetime

class OlistDataIntegration:
    """Integrate multiple Olist data sources"""
    
    def __init__(self, data_path: str = "data/raw"):
        """
        Initialize data integration
        
        Args:
            data_path: Path to raw data directory
        """
        self.data_path = Path(data_path)
        self.customers = None
        self.orders = None
        self.order_items = None
        self.order_payments = None
        self.order_reviews = None
        self.products = None
        self.sellers = None
        self.geolocation = None
        self.product_translation = None
        
    def load_all_datasets(self) -> None:
        """Load all Olist CSV files"""
        logging.info("Loading Olist datasets...")
        
        try:
            self.customers = pd.read_csv(self.data_path / 'olist_customers_dataset.csv')
            self.orders = pd.read_csv(self.data_path / 'olist_orders_dataset.csv')
            self.order_items = pd.read_csv(self.data_path / 'olist_order_items_dataset.csv')
            self.order_payments = pd.read_csv(self.data_path / 'olist_order_payments_dataset.csv')
            self.order_reviews = pd.read_csv(self.data_path / 'olist_order_reviews_dataset.csv')
            self.products = pd.read_csv(self.data_path / 'olist_products_dataset.csv')
            self.sellers = pd.read_csv(self.data_path / 'olist_sellers_dataset.csv')
            self.geolocation = pd.read_csv(self.data_path / 'olist_geolocation_dataset.csv')
            self.product_translation = pd.read_csv(
                self.data_path / 'product_category_name_translation.csv'
            )
            
            logging.info(" All datasets loaded successfully")
            self._print_data_summary()
            
        except Exception as e:
            logging.error(f"Error loading datasets: {str(e)}")
            raise
    
    def _print_data_summary(self) -> None:
        """Print summary of loaded datasets"""
        print("\n" + "="*70)
        print("LOADED DATASETS SUMMARY")
        print("="*70)
        print(f"Customers:        {len(self.customers):>8,} rows")
        print(f"Orders:           {len(self.orders):>8,} rows")
        print(f"Order Items:      {len(self.order_items):>8,} rows")
        print(f"Order Payments:   {len(self.order_payments):>8,} rows")
        print(f"Order Reviews:    {len(self.order_reviews):>8,} rows")
        print(f"Products:         {len(self.products):>8,} rows")
        print(f"Sellers:          {len(self.sellers):>8,} rows")
        print(f"Geolocation:      {len(self.geolocation):>8,} rows")
        print("="*70 + "\n")
    
    def preprocess_dates(self) -> None:
        """Convert date columns to datetime format"""
        logging.info("Preprocessing date columns...")
        
        date_columns = [
            'order_purchase_timestamp',
            'order_approved_at',
            'order_delivered_carrier_date',
            'order_delivered_customer_date',
            'order_estimated_delivery_date'
        ]
        
        for col in date_columns:
            if col in self.orders.columns:
                self.orders[col] = pd.to_datetime(self.orders[col], errors='coerce')
        
        # Review dates
        if 'review_creation_date' in self.order_reviews.columns:
            self.order_reviews['review_creation_date'] = pd.to_datetime(
                self.order_reviews['review_creation_date'], errors='coerce'
            )
        
        logging.info(" Date preprocessing complete")
    
    def clean_data(self) -> None:
        """Clean and handle missing values"""
        logging.info("Cleaning data...")
        
        # Remove orders without customer_id
        initial_orders = len(self.orders)
        self.orders = self.orders[self.orders['customer_id'].notna()]
        removed = initial_orders - len(self.orders)
        logging.info(f"Removed {removed} orders without customer_id")
        
        # Filter only delivered orders for CLV calculation
        delivered_statuses = ['delivered', 'shipped']
        self.orders = self.orders[
            self.orders['order_status'].isin(delivered_statuses)
        ]
        logging.info(f"Filtered to {len(self.orders)} delivered/shipped orders")
        
        logging.info(" Data cleaning complete")
    
    def integrate_order_data(self) -> pd.DataFrame:
        """
        Integrate orders with items, payments, and reviews
        
        Returns:
            Integrated order-level dataframe
        """
        logging.info("Integrating order-level data...")
        
        # Start with orders
        df = self.orders.copy()
        
        # Add order items (aggregate by order)
        order_items_agg = self.order_items.groupby('order_id').agg({
            'price': ['sum', 'mean', 'count'],
            'freight_value': 'sum',
            'product_id': 'nunique'
        }).reset_index()
        
        order_items_agg.columns = [
            'order_id', 'total_price', 'avg_item_price', 
            'num_items', 'total_freight', 'unique_products'
        ]
        
        df = df.merge(order_items_agg, on='order_id', how='left')
        
        # Add payment information (aggregate by order)
        payment_agg = self.order_payments.groupby('order_id').agg({
            'payment_type': lambda x: ','.join(x.unique()),
            'payment_installments': 'max',
            'payment_value': 'sum'
        }).reset_index()
        
        payment_agg.columns = [
            'order_id', 'payment_types', 
            'max_installments', 'total_payment'
        ]
        
        df = df.merge(payment_agg, on='order_id', how='left')
        
        # Add review scores
        review_agg = self.order_reviews.groupby('order_id').agg({
            'review_score': 'mean',
            'review_comment_message': lambda x: x.notna().sum()
        }).reset_index()
        
        review_agg.columns = ['order_id', 'review_score', 'num_comments']
        
        df = df.merge(review_agg, on='order_id', how='left')
        
        # Fill missing review scores with median
        df['review_score'].fillna(df['review_score'].median(), inplace=True)
        df['num_comments'].fillna(0, inplace=True)
        
        logging.info(f" Order integration complete: {len(df)} orders")
        return df
    
    def create_customer_master(self, integrated_orders: pd.DataFrame) -> pd.DataFrame:
        """
        Create master customer-level dataset
        
        Args:
            integrated_orders: Integrated order-level data
        
        Returns:
            Customer-level master dataset
        """
        logging.info("Creating customer master dataset...")
        
        # Start with customers
        customer_master = self.customers.copy()
        
        # Aggregate order-level data to customer level
        customer_agg = integrated_orders.groupby('customer_id').agg({
            # Recency (days since last order)
            'order_purchase_timestamp': 'max',
            
            # Frequency
            'order_id': 'count',
            
            # Monetary
            'total_payment': ['sum', 'mean', 'std'],
            
            # Order characteristics
            'num_items': ['sum', 'mean'],
            'unique_products': ['sum', 'mean'],
            'total_freight': ['sum', 'mean'],
            
            # Payment behavior
            'max_installments': 'max',
            
            # Review behavior
            'review_score': 'mean',
            'num_comments': 'sum',
            
            # Order status
            'order_status': lambda x: (x == 'delivered').sum()
        }).reset_index()
        
        # Flatten column names
        customer_agg.columns = [
            'customer_id',
            'last_order_date',
            'order_frequency',
            'total_revenue', 'avg_order_value', 'std_order_value',
            'total_items_purchased', 'avg_items_per_order',
            'total_unique_products', 'avg_unique_products_per_order',
            'total_freight_paid', 'avg_freight_per_order',
            'max_installments_used',
            'avg_review_score',
            'total_review_comments',
            'num_delivered_orders'
        ]
        
        # Calculate recency (days since last order)
        reference_date = integrated_orders['order_purchase_timestamp'].max()
        customer_agg['recency_days'] = (
            reference_date - customer_agg['last_order_date']
        ).dt.days
        
        # Merge with customer master
        customer_master = customer_master.merge(
            customer_agg, on='customer_id', how='left'
        )
        
        # Add geographic information
        geo_info = self._aggregate_geolocation()
        customer_master = customer_master.merge(
            geo_info, on='customer_zip_code_prefix', how='left'
        )
        
        # Handle missing values
        customer_master.fillna({
            'order_frequency': 0,
            'total_revenue': 0,
            'avg_order_value': 0,
            'recency_days': 999
        }, inplace=True)
        
        logging.info(f" Customer master created: {len(customer_master)} customers")
        return customer_master
    
    def _aggregate_geolocation(self) -> pd.DataFrame:
        """Aggregate geolocation data by zip code"""
        geo_agg = self.geolocation.groupby('geolocation_zip_code_prefix').agg({
            'geolocation_lat': 'mean',
            'geolocation_lng': 'mean',
            'geolocation_city': lambda x: x.mode()[0] if len(x.mode()) > 0 else None,
            'geolocation_state': lambda x: x.mode()[0] if len(x.mode()) > 0 else None
        }).reset_index()
        
        geo_agg.columns = [
            'customer_zip_code_prefix', 'avg_latitude', 'avg_longitude',
            'primary_city', 'state'
        ]
        
        return geo_agg
    
    def save_processed_data(self, 
                           integrated_orders: pd.DataFrame,
                           customer_master: pd.DataFrame,
                           output_path: str = "data/processed") -> None:
        """
        Save processed datasets
        
        Args:
            integrated_orders: Integrated order-level data
            customer_master: Customer master dataset
            output_path: Output directory path
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save datasets
        integrated_orders.to_csv(
            output_path / 'integrated_orders.csv', index=False
        )
        customer_master.to_csv(
            output_path / 'master_customer_dataset.csv', index=False
        )
        
        logging.info(f" Processed data saved to {output_path}")
        
        # Print final summary
        print("\n" + "="*70)
        print("PROCESSED DATA SUMMARY")
        print("="*70)
        print(f"Integrated Orders:  {len(integrated_orders):>8,} rows")
        print(f"Customer Master:    {len(customer_master):>8,} rows")
        print(f"Columns in Master:  {len(customer_master.columns):>8}")
        print("="*70 + "\n")


def main():
    """Main execution function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n Starting Data Integration and Preprocessing...\n")
    
    # Initialize integration
    integrator = OlistDataIntegration(data_path="data/raw")
    
    # Load all datasets
    integrator.load_all_datasets()
    
    # Preprocess
    integrator.preprocess_dates()
    integrator.clean_data()
    
    # Integrate
    integrated_orders = integrator.integrate_order_data()
    customer_master = integrator.create_customer_master(integrated_orders)
    
    # Save
    integrator.save_processed_data(integrated_orders, customer_master)
    
    print("\n Data integration and preprocessing complete!\n")


if __name__ == "__main__":
    main()
