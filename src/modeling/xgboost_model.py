

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class XGBoostCLVModel:
    """XGBoost model for CLV prediction"""
    
    def __init__(self, config: dict):
        """
        Initialize XGBoost model
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.model = XGBClassifier(
            n_estimators=config.get('n_estimators', 200),
            max_depth=config.get('max_depth', 8),
            learning_rate=config.get('learning_rate', 0.05),
            subsample=config.get('subsample', 0.8),
            colsample_bytree=config.get('colsample_bytree', 0.8),
            random_state=config.get('random_state', 42),
            eval_metric='mlogloss',
            verbosity=1
        )
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.feature_importance = None
        self.metrics = {}
    
    def fit(self, X: pd.DataFrame, y: pd.Series, 
            eval_set: tuple = None, early_stopping_rounds: int = 20) -> 'XGBoostCLVModel':
        """
        Train XGBoost model
        
        Args:
            X: Feature matrix
            y: Target labels
            eval_set: Validation set for early stopping
            early_stopping_rounds: Rounds for early stopping
        
        Returns:
            Self
        """
        logging.info("Training XGBoost Model...")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Prepare evaluation set if provided
        if eval_set is not None:
            X_val, y_val = eval_set
            y_val_encoded = self.label_encoder.transform(y_val)
            eval_set_encoded = [(X_val, y_val_encoded)]
        else:
            eval_set_encoded = None
        
        # Train model
        self.model.fit(
            X, y_encoded,
            eval_set=eval_set_encoded,
            verbose=False
        )
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logging.info(" XGBoost model trained")
        logging.info(f"Number of estimators: {self.model.n_estimators}")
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
        logging.info("Evaluating XGBoost Model...")
        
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
        
        logging.info(" XGBoost model evaluated")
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
        sns.barplot(data=top_features, x='importance', y='feature', palette='rocket')
        plt.title('XGBoost - Top Feature Importance', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        
        # Save plot
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path / 'xgb_feature_importance.png', dpi=300, bbox_inches='tight')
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
        
        model_file = output_path / 'xgboost_model.pkl'
        joblib.dump(self, model_file)
        
        logging.info(f" Model saved to {model_file}")
    
    @classmethod
    def load_model(cls, model_path: str) -> 'XGBoostCLVModel':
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
        print("XGBOOST MODEL PERFORMANCE")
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
    
    print("\n Training XGBoost Model...\n")
    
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
    
    # Split data (with validation set)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )
    
    logging.info(f"Training set: {len(X_train)} samples")
    logging.info(f"Validation set: {len(X_val)} samples")
    logging.info(f"Test set: {len(X_test)} samples")
    logging.info(f"Features: {len(feature_columns)}")
    
    # Model configuration
    config = {
        'n_estimators': 200,
        'max_depth': 8,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    }
    
    # Initialize and train model
    model = XGBoostCLVModel(config)
    model.fit(X_train, y_train, eval_set=(X_val, y_val))
    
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
    
    print("\n XGBoost model training complete!\n")


if __name__ == "__main__":
    main()
