

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class RandomForestCLVModel:
    """Random Forest model for CLV prediction"""
    
    def __init__(self, config: dict):
        """
        Initialize Random Forest model
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.model = RandomForestClassifier(
            n_estimators=config.get('n_estimators', 200),
            max_depth=config.get('max_depth', 15),
            min_samples_split=config.get('min_samples_split', 10),
            min_samples_leaf=config.get('min_samples_leaf', 5),
            random_state=config.get('random_state', 42),
            n_jobs=config.get('n_jobs', -1),
            verbose=1
        )
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.feature_importance = None
        self.metrics = {}
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'RandomForestCLVModel':
        """
        Train Random Forest model
        
        Args:
            X: Feature matrix
            y: Target labels
        
        Returns:
            Self
        """
        logging.info("Training Random Forest Model...")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Train model
        self.model.fit(X, y_encoded)
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logging.info(" Random Forest model trained")
        logging.info(f"Number of trees: {self.model.n_estimators}")
        logging.info(f"Number of features: {len(self.feature_names)}")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict CLV categories
        
        Args:
            X: Feature matrix
        
        Returns:
            Predicted labels
        """
        # Predict encoded labels
        y_pred_encoded = self.model.predict(X)
        
        # Decode to original labels
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
        
        return y_pred
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Feature matrix
        
        Returns:
            Class probabilities
        """
        return self.model.predict_proba(X)
    
    def evaluate(self, X: pd.DataFrame, y_true: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X: Feature matrix
            y_true: True labels
        
        Returns:
            Dictionary of metrics
        """
        logging.info("Evaluating Random Forest Model...")
        
        # Get predictions
        y_pred = self.predict(X)
        y_true_encoded = self.label_encoder.transform(y_true)
        y_pred_encoded = self.label_encoder.transform(y_pred)
        
        # Get probabilities for ROC-AUC
        y_proba = self.predict_proba(X)
        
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
        
        # Calculate ROC-AUC (multi-class)
        try:
            self.metrics['roc_auc_ovr'] = roc_auc_score(
                y_true_encoded, y_proba, multi_class='ovr', average='weighted'
            )
        except:
            self.metrics['roc_auc_ovr'] = 0.0
        
        logging.info(" Random Forest model evaluated")
        return self.metrics
    
    def get_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """
        Get top N most important features
        
        Args:
            top_n: Number of top features to return
        
        Returns:
            DataFrame with feature importance
        """
        if self.feature_importance is None:
            logging.warning("Model not trained yet")
            return None
        
        return self.feature_importance.head(top_n)
    
    def plot_feature_importance(self, top_n: int = 15, 
                               output_path: str = "outputs/visualizations") -> None:
        """
        Plot feature importance
        
        Args:
            top_n: Number of top features to plot
            output_path: Output directory for plot
        """
        if self.feature_importance is None:
            logging.warning("Model not trained yet")
            return
        
        # Get top features
        top_features = self.get_feature_importance(top_n)
        
        # Create plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
        plt.title('Random Forest - Top Feature Importance', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        
        # Save plot
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path / 'rf_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f" Feature importance plot saved to {output_path}")
    
    def save_model(self, output_path: str = "outputs/models") -> None:
        """
        Save model
        
        Args:
            output_path: Output directory path
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        model_file = output_path / 'random_forest_model.pkl'
        joblib.dump(self, model_file)
        
        logging.info(f" Model saved to {model_file}")
    
    @classmethod
    def load_model(cls, model_path: str) -> 'RandomForestCLVModel':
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
        print("RANDOM FOREST MODEL PERFORMANCE")
        print("="*70)
        print(f"Accuracy:             {self.metrics['accuracy']:.4f}")
        print(f"Precision (Macro):    {self.metrics['precision_macro']:.4f}")
        print(f"Recall (Macro):       {self.metrics['recall_macro']:.4f}")
        print(f"F1 Score (Macro):     {self.metrics['f1_macro']:.4f}")
        print(f"ROC-AUC (OvR):        {self.metrics.get('roc_auc_ovr', 0):.4f}")
        print("-"*70)
        print(f"Precision (Weighted):  {self.metrics['precision_weighted']:.4f}")
        print(f"Recall (Weighted):     {self.metrics['recall_weighted']:.4f}")
        print(f"F1 Score (Weighted):   {self.metrics['f1_weighted']:.4f}")
        print("="*70 + "\n")


def main():
    """Main execution function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n Training Random Forest Model...\n")
    
    # Load feature data
    features = pd.read_csv('data/processed/customer_features.csv')
    
    # Select model features
    from sklearn.model_selection import train_test_split
    
    feature_columns = [
        'R_score', 'F_score', 'M_score', 'RFM_score',
        'total_revenue', 'avg_order_value', 'std_order_value',
        'order_frequency', 'purchase_velocity',
        'recency_days', 'customer_lifetime_days',
        'total_items_purchased', 'items_per_order',
        'total_unique_products', 'product_diversity',
        'review_engagement', 'avg_review_score',
        'order_consistency', 'completion_rate',
        'payment_flexibility', 'freight_tolerance',
        'engagement_score'
    ]
    
    X = features[feature_columns].fillna(0)
    y = features['clv_category']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logging.info(f"Training set: {len(X_train)} samples")
    logging.info(f"Test set: {len(X_test)} samples")
    logging.info(f"Features: {len(feature_columns)}")
    
    # Model configuration
    config = {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 10,
        'min_samples_leaf': 5,
        'random_state': 42,
        'n_jobs': -1
    }
    
    # Initialize and train model
    model = RandomForestCLVModel(config)
    model.fit(X_train, y_train)
    
    # Evaluate on test set
    metrics = model.evaluate(X_test, y_test)
    model.print_performance()
    
    # Show feature importance
    print("\nTop 10 Most Important Features:")
    print(model.get_feature_importance(10))
    
    # Plot feature importance
    model.plot_feature_importance(top_n=15)
    
    # Save model
    model.save_model()
    
    print("\n Random Forest model training complete!\n")


if __name__ == "__main__":
    main()
