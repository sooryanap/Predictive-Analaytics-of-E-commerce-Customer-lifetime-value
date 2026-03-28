

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Dict
from sklearn.preprocessing import StandardScaler

class CustomerFeatureEngineering:
    """Create customer features for CLV prediction"""
    
    def __init__(self, customer_data: pd.DataFrame):
        """
        Initialize feature engineering
        
        Args:
            customer_data: Customer master dataset
        """
        self.data = customer_data.copy()
        self.rfm_segments = None
        self.features = None
        
    def calculate_rfm_scores(self, 
                            recency_bins: list = [30, 90, 180, 365],
                            frequency_bins: list = [1, 2, 5, 10],
                            monetary_quantiles: list = [0.25, 0.50, 0.75]) -> pd.DataFrame:
        """
        Calculate RFM scores and segments
        
        Args:
            recency_bins: Bins for recency scoring
            frequency_bins: Bins for frequency scoring
            monetary_quantiles: Quantiles for monetary scoring
        
        Returns:
            DataFrame with RFM scores
        """
        logging.info("Calculating RFM scores...")
        
        df = self.data.copy()
        
        # Recency Score (inverse - lower is better)
        # Score 5 = most recent, Score 1 = least recent
        recency_bins_list = [0] + recency_bins + [np.inf]
        df['R_score'] = pd.cut(
            df['recency_days'],
            bins=recency_bins_list,
            labels=[5, 4, 3, 2, 1],
            include_lowest=True
        ).astype(int)
        
        # Frequency Score (higher is better)
        # Create bins: [0, 1, 2, 5, 10, infinity]
        freq_bins = [0] + frequency_bins + [np.inf]
        # This creates 5 intervals, need 5 labels
        df['F_score'] = pd.cut(
            df['order_frequency'],
            bins=freq_bins,
            labels=[1, 2, 3, 4, 5],
            include_lowest=True
        ).astype(int)
        
        # Monetary Score (higher is better)
        df['M_score'] = pd.qcut(
            df['total_revenue'],
            q=[0] + monetary_quantiles + [1],
            labels=[1, 2, 3, 4],
            duplicates='drop'
        ).astype(int)
        
        # Combined RFM Score
        df['RFM_score'] = (
            df['R_score'] * 100 + 
            df['F_score'] * 10 + 
            df['M_score']
        )
        
        # RFM Segment Classification
        df['RFM_segment'] = df.apply(self._classify_rfm_segment, axis=1)
        
        logging.info(" RFM scores calculated")
        self.rfm_segments = df
        return df
    
    def _classify_rfm_segment(self, row: pd.Series) -> str:
        """
        Classify customer into RFM segment
        
        Args:
            row: Customer row with RFM scores
        
        Returns:
            Segment name
        """
        r, f, m = row['R_score'], row['F_score'], row['M_score']
        
        # Champions: High R, F, M
        if r >= 4 and f >= 4 and m >= 3:
            return 'Champions'
        
        # Loyal Customers: High F and M, moderate R
        elif f >= 4 and m >= 3:
            return 'Loyal Customers'
        
        # Potential Loyalists: High R and F, moderate M
        elif r >= 4 and f >= 3:
            return 'Potential Loyalists'
        
        # Recent Customers: High R, low F and M
        elif r >= 4 and f <= 2:
            return 'Recent Customers'
        
        # At Risk: Low R, high F and M
        elif r <= 2 and f >= 3 and m >= 3:
            return 'At Risk'
        
        # Hibernating: Low R, F, and M
        elif r <= 2 and f <= 2:
            return 'Hibernating'
        
        # Others
        else:
            return 'Others'
    
    def create_engagement_features(self) -> pd.DataFrame:
        """
        Create customer engagement features
        
        Returns:
            DataFrame with engagement features
        """
        logging.info("Creating engagement features...")
        
        df = self.rfm_segments.copy()
        
        # 1. Review Engagement
        df['review_engagement'] = (
            df['avg_review_score'] * 0.6 + 
            (df['total_review_comments'] > 0).astype(int) * 0.4
        )
        
        # 2. Purchase Diversity
        df['product_diversity'] = df['total_unique_products'] / df['order_frequency'].clip(lower=1)
        
        # 3. Order Value Consistency (inverse of std/mean)
        df['order_consistency'] = 1 - (
            df['std_order_value'] / df['avg_order_value'].clip(lower=1)
        ).clip(upper=1)
        df['order_consistency'].fillna(0, inplace=True)
        
        # 4. Payment Flexibility (use of installments)
        df['payment_flexibility'] = (df['max_installments_used'] > 1).astype(int)
        
        # 5. Freight Tolerance (freight as % of order value)
        df['freight_tolerance'] = (
            df['avg_freight_per_order'] / df['avg_order_value'].clip(lower=1)
        ).clip(upper=1)
        
        # 6. Order Completion Rate
        df['completion_rate'] = (
            df['num_delivered_orders'] / df['order_frequency'].clip(lower=1)
        )
        
        # 7. Customer Lifetime (days since first order)
        df['customer_lifetime_days'] = (
            df['recency_days'] + 
            (df['order_frequency'] - 1) * 30  # Approximate
        )
        
        # 8. Purchase Velocity (orders per month)
        df['purchase_velocity'] = (
            df['order_frequency'] / (df['customer_lifetime_days'] / 30).clip(lower=1)
        )
        
        # 9. Average Items per Order
        df['items_per_order'] = df['avg_items_per_order']
        
        # 10. Composite Engagement Score
        df['engagement_score'] = (
            df['review_engagement'] * 0.2 +
            df['product_diversity'] * 0.2 +
            df['order_consistency'] * 0.15 +
            df['completion_rate'] * 0.15 +
            df['purchase_velocity'] * 0.3
        )
        
        # Normalize engagement score to 0-1
        df['engagement_score'] = (
            (df['engagement_score'] - df['engagement_score'].min()) /
            (df['engagement_score'].max() - df['engagement_score'].min())
        )
        
        logging.info(" Engagement features created")
        self.features = df
        return df
    
    def calculate_clv_target(self, 
                            prediction_period_days: int = 365,
                            discount_rate: float = 0.10) -> pd.DataFrame:
        """
        Calculate Customer Lifetime Value as target variable
        
        Args:
            prediction_period_days: Period to predict CLV for (days)
            discount_rate: Discount rate for NPV calculation
        
        Returns:
            DataFrame with CLV targets
        """
        logging.info("Calculating CLV targets...")
        
        df = self.features.copy()
        
        # Simple CLV = Average Order Value * Purchase Frequency * Customer Lifetime Value
        # Predicted future value based on historical behavior
        
        # 1. Expected number of purchases in prediction period
        expected_purchases = (
            df['purchase_velocity'] * (prediction_period_days / 30)
        ).clip(lower=0)
        
        # 2. Expected revenue per purchase
        expected_revenue_per_purchase = df['avg_order_value']
        
        # 3. Predicted CLV (discounted)
        months = prediction_period_days / 30
        discount_factor = (1 - (1 + discount_rate) ** -months) / discount_rate
        
        df['predicted_clv'] = (
            expected_purchases * 
            expected_revenue_per_purchase * 
            discount_factor
        )
        
        # 4. CLV Categories for classification
        clv_thresholds = [0, 100, 500, 1500, np.inf]
        clv_labels = ['Low', 'Medium', 'High', 'Premium']
        
        df['clv_category'] = pd.cut(
            df['predicted_clv'],
            bins=clv_thresholds,
            labels=clv_labels,
            include_lowest=True
        )
        
        # 5. Binary High-Value Customer flag
        df['high_value_customer'] = (df['predicted_clv'] >= 500).astype(int)
        
        logging.info(" CLV targets calculated")
        
        # Print CLV distribution
        print("\n" + "="*70)
        print("CLV TARGET DISTRIBUTION")
        print("="*70)
        print(df['clv_category'].value_counts().sort_index())
        print(f"\nMean CLV: R$ {df['predicted_clv'].mean():.2f}")
        print(f"Median CLV: R$ {df['predicted_clv'].median():.2f}")
        print(f"High-Value Customers: {df['high_value_customer'].sum()} ({df['high_value_customer'].mean()*100:.1f}%)")
        print("="*70 + "\n")
        
        self.features = df
        return df
    
    def select_model_features(self) -> Tuple[pd.DataFrame, list]:
        """
        Select and prepare features for modeling
        
        Returns:
            Tuple of (feature DataFrame, list of feature names)
        """
        logging.info("Selecting model features...")
        
        # Select relevant features
        feature_columns = [
            # RFM
            'R_score', 'F_score', 'M_score', 'RFM_score',
            
            # Monetary
            'total_revenue', 'avg_order_value', 'std_order_value',
            
            # Frequency
            'order_frequency', 'purchase_velocity',
            
            # Recency
            'recency_days', 'customer_lifetime_days',
            
            # Order characteristics
            'total_items_purchased', 'items_per_order',
            'total_unique_products', 'product_diversity',
            
            # Engagement
            'review_engagement', 'avg_review_score',
            'order_consistency', 'completion_rate',
            
            # Payment
            'payment_flexibility', 'freight_tolerance',
            
            # Composite
            'engagement_score'
        ]
        
        # Create feature matrix
        X = self.features[feature_columns].copy()
        
        # Handle any remaining missing values
        X.fillna(0, inplace=True)
        
        logging.info(f" Selected {len(feature_columns)} features")
        
        return X, feature_columns
    
    def save_features(self, output_path: str = "data/processed") -> None:
        """
        Save engineered features
        
        Args:
            output_path: Output directory path
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save full feature set
        self.features.to_csv(
            output_path / 'customer_features.csv', index=False
        )
        
        # Save RFM segments separately (only if customer_id exists)
        rfm_cols = ['R_score', 'F_score', 'M_score', 'RFM_score', 'RFM_segment']
        if 'customer_id' in self.features.columns:
            rfm_cols = ['customer_id'] + rfm_cols
        
        self.features[rfm_cols].to_csv(
            output_path / 'rfm_segments.csv', index=False
        )
        
        # Save CLV targets (only if customer_id exists)
        clv_cols = ['predicted_clv', 'clv_category', 'high_value_customer']
        if 'customer_id' in self.features.columns:
            clv_cols = ['customer_id'] + clv_cols
        
        self.features[clv_cols].to_csv(
            output_path / 'clv_labels.csv', index=False
        )
        
        logging.info(f" Features saved to {output_path}")


def main():
    """Main execution function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n  Starting Feature Engineering...\n")
    
    # Load processed customer data
    customer_data = pd.read_csv('data/processed/master_customer_dataset.csv')
    logging.info(f"Loaded {len(customer_data)} customers")
    
    # Initialize feature engineering
    feature_eng = CustomerFeatureEngineering(customer_data)
    
    # Calculate RFM scores
    rfm_data = feature_eng.calculate_rfm_scores()
    
    # Create engagement features
    engagement_data = feature_eng.create_engagement_features()
    
    # Calculate CLV targets
    final_data = feature_eng.calculate_clv_target()
    
    # Select model features
    X, feature_names = feature_eng.select_model_features()
    print(f"\n Model Features: {len(feature_names)}")
    for i, feat in enumerate(feature_names, 1):
        print(f"  {i:2d}. {feat}")
    
    # Save features
    feature_eng.save_features()
    
    print("\n Feature engineering complete!\n")


if __name__ == "__main__":
    main()