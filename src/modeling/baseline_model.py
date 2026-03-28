

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

class RFMBaselineModel:
    """Baseline model using RFM segmentation"""
    
    def __init__(self):
        """Initialize baseline model"""
        self.segment_to_clv = {
            'Champions': 'Premium',
            'Loyal Customers': 'High',
            'Potential Loyalists': 'High',
            'Recent Customers': 'Medium',
            'At Risk': 'Medium',
            'Hibernating': 'Low',
            'Others': 'Medium'
        }
        self.predictions = None
        self.metrics = {}
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'RFMBaselineModel':
        """
        Fit baseline model (rule-based, no actual training)
        
        Args:
            X: Feature matrix with RFM_segment column
            y: Target labels (CLV categories)
        
        Returns:
            Self
        """
        logging.info("Fitting RFM Baseline Model...")
        
        # Verify RFM_segment column exists
        if 'RFM_segment' not in X.columns:
            raise ValueError("RFM_segment column required for baseline model")
        
        # Calculate segment-to-CLV mapping from training data
        # This improves the baseline by learning from actual data
        segment_clv_dist = pd.crosstab(
            X['RFM_segment'], y, normalize='index'
        )
        
        # Update mapping based on most common CLV category per segment
        self.segment_to_clv = {}
        for segment in segment_clv_dist.index:
            most_common_clv = segment_clv_dist.loc[segment].idxmax()
            self.segment_to_clv[segment] = most_common_clv
        
        logging.info(" Baseline model fitted")
        logging.info(f"Segment mappings: {self.segment_to_clv}")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict CLV categories based on RFM segments
        
        Args:
            X: Feature matrix with RFM_segment column
        
        Returns:
            Predicted CLV categories
        """
        if 'RFM_segment' not in X.columns:
            raise ValueError("RFM_segment column required for prediction")
        
        # Map segments to CLV categories
        predictions = X['RFM_segment'].map(self.segment_to_clv)
        
        # Handle unmapped segments
        predictions.fillna('Medium', inplace=True)
        
        self.predictions = predictions.values
        return self.predictions
    
    def evaluate(self, X: pd.DataFrame, y_true: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X: Feature matrix
            y_true: True labels
        
        Returns:
            Dictionary of metrics
        """
        logging.info("Evaluating RFM Baseline Model...")
        
        # Get predictions
        y_pred = self.predict(X)
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        logging.info(" Baseline model evaluated")
        return self.metrics
    
    def get_segment_distribution(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Get distribution of RFM segments
        
        Args:
            X: Feature matrix
        
        Returns:
            Segment distribution dataframe
        """
        segment_dist = X['RFM_segment'].value_counts().reset_index()
        segment_dist.columns = ['Segment', 'Count']
        segment_dist['Percentage'] = (
            segment_dist['Count'] / len(X) * 100
        ).round(2)
        
        return segment_dist
    
    def save_model(self, output_path: str = "outputs/models") -> None:
        """
        Save model
        
        Args:
            output_path: Output directory path
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        model_file = output_path / 'rfm_baseline_model.pkl'
        joblib.dump(self, model_file)
        
        logging.info(f" Model saved to {model_file}")
    
    @classmethod
    def load_model(cls, model_path: str) -> 'RFMBaselineModel':
        """
        Load saved model
        
        Args:
            model_path: Path to saved model
        
        Returns:
            Loaded model
        """
        return joblib.load(model_path)
    
    def print_performance(self) -> None:
        """Print model performance metrics"""
        if not self.metrics:
            logging.warning("No metrics available. Run evaluate() first.")
            return
        
        print("\n" + "="*70)
        print("RFM BASELINE MODEL PERFORMANCE")
        print("="*70)
        print(f"Accuracy:            {self.metrics['accuracy']:.4f}")
        print(f"Precision (Macro):   {self.metrics['precision_macro']:.4f}")
        print(f"Recall (Macro):      {self.metrics['recall_macro']:.4f}")
        print(f"F1 Score (Macro):    {self.metrics['f1_macro']:.4f}")
        print("-"*70)
        print(f"Precision (Weighted): {self.metrics['precision_weighted']:.4f}")
        print(f"Recall (Weighted):    {self.metrics['recall_weighted']:.4f}")
        print(f"F1 Score (Weighted):  {self.metrics['f1_weighted']:.4f}")
        print("="*70 + "\n")


def main():
    """Main execution function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n Training RFM Baseline Model...\n")
    
    # Load feature data
    features = pd.read_csv('data/processed/customer_features.csv')
    
    # Prepare data
    from sklearn.model_selection import train_test_split
    
    # Features and target
    X = features.copy()
    y = features['clv_category']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logging.info(f"Training set: {len(X_train)} samples")
    logging.info(f"Test set: {len(X_test)} samples")
    
    # Initialize and train model
    model = RFMBaselineModel()
    model.fit(X_train, y_train)
    
    # Evaluate on test set
    metrics = model.evaluate(X_test, y_test)
    model.print_performance()
    
    # Show segment distribution
    print("RFM Segment Distribution:")
    print(model.get_segment_distribution(X_test))
    
    # Save model
    model.save_model()
    
    print("\n Baseline model training complete!\n")


if __name__ == "__main__":
    main()
