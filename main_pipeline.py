

import logging
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Import project modules
from src.utils.config_loader import ConfigLoader, setup_logging, setup_directories
from src.data_acquisition.kaggle_downloader import KaggleDataAcquisition
from src.preprocessing.data_integration import OlistDataIntegration
from src.feature_engineering.customer_features import CustomerFeatureEngineering
from src.modeling.baseline_model import RFMBaselineModel
from src.modeling.random_forest_model import RandomForestCLVModel
from src.modeling.xgboost_model import XGBoostCLVModel
from src.evaluation.model_comparison import ModelComparison

class CLVPredictionPipeline:
    """Main pipeline for CLV prediction"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config = ConfigLoader(config_path)
        setup_logging(self.config)
        setup_directories(self.config)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("="*80)
        self.logger.info("CLV PREDICTION PIPELINE INITIALIZED")
        self.logger.info("Dissertation: Predictive Analytics for E-commerce CLV")
        self.logger.info("="*80)
    
    def run_data_acquisition(self, force_download: bool = False) -> None:
        """
        Step 1: Download and verify Olist dataset
        
        Args:
            force_download: Force re-download even if files exist
        """
        print("\n" + "="*80)
        print("STEP 1: DATA ACQUISITION")
        print("="*80)
        
        dataset_name = self.config.get('data.kaggle.dataset')
        download_path = self.config.get('data.kaggle.download_path')
        
        self.logger.info(f"Downloading dataset: {dataset_name}")
        
        acquirer = KaggleDataAcquisition(dataset_name, download_path)
        acquirer.download_dataset(force=force_download)
        
        # Verify files
        expected_files = self.config.get('data.raw_files')
        if acquirer.verify_dataset(expected_files):
            self.logger.info(" Dataset verification successful")
        else:
            self.logger.error(" Dataset verification failed")
            raise RuntimeError("Dataset verification failed")
        
        # Print summary
        acquirer.print_dataset_summary()
    
    def run_data_preprocessing(self) -> None:
        """Step 2: Integrate and preprocess multi-source data"""
        print("\n" + "="*80)
        print("STEP 2: DATA PREPROCESSING & INTEGRATION")
        print("="*80)
        
        self.logger.info("Starting data integration...")
        
        data_path = self.config.get('data.kaggle.download_path')
        integrator = OlistDataIntegration(data_path)
        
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
        
        self.logger.info(" Data preprocessing complete")
    
    def run_feature_engineering(self) -> None:
        """Step 3: Create RFM scores and engagement features"""
        print("\n" + "="*80)
        print("STEP 3: FEATURE ENGINEERING")
        print("="*80)
        
        self.logger.info("Starting feature engineering...")
        
        # Load processed data
        customer_data = pd.read_csv(
            self.config.get('data.processed.master_dataset')
        )
        
        # Initialize feature engineering
        feature_eng = CustomerFeatureEngineering(customer_data)
        
        # Calculate RFM scores
        rfm_config = self.config.get('features.rfm')
        feature_eng.calculate_rfm_scores(
            recency_bins=rfm_config['recency_periods'],
            frequency_bins=rfm_config['frequency_bins'],
            monetary_quantiles=rfm_config['monetary_quantiles']
        )
        
        # Create engagement features
        feature_eng.create_engagement_features()
        
        # Calculate CLV targets
        clv_config = self.config.get('features.clv')
        feature_eng.calculate_clv_target(
            prediction_period_days=clv_config['prediction_period_days'],
            discount_rate=clv_config['discount_rate']
        )
        
        # Save features
        feature_eng.save_features()
        
        self.logger.info(" Feature engineering complete")
    
    def run_model_training(self) -> dict:
        """Step 4: Train all models and evaluate"""
        print("\n" + "="*80)
        print("STEP 4: MODEL TRAINING & EVALUATION")
        print("="*80)
        
        self.logger.info("Starting model training...")
        
        # Load features
        features = pd.read_csv(self.config.get('data.processed.features_dataset'))
        
        # Define feature columns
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
        
        # Prepare data - keep full features for baseline
        X_full = features.copy()
        X_ml = features[feature_columns].fillna(0)
        y = features['clv_category']
        
        # Split data
        train_config = self.config.get('training')
        
        # Split for baseline (needs RFM_segment)
        X_full_train, X_full_test, y_train, y_test = train_test_split(
            X_full, y, 
            test_size=train_config['test_size'],
            random_state=train_config['random_state'],
            stratify=y
        )
        
        # Split for ML models (just features)
        X_train, X_test = X_full_train[feature_columns], X_full_test[feature_columns]
        
        # Further split for validation
        X_train_ml, X_val, y_train_ml, y_val = train_test_split(
            X_train, y_train,
            test_size=train_config['validation_size'],
            random_state=train_config['random_state'],
            stratify=y_train
        )
        
        self.logger.info(f"Training set: {len(X_train)} samples")
        self.logger.info(f"Validation set: {len(X_val)} samples")
        self.logger.info(f"Test set: {len(X_test)} samples")
        
        # Initialize comparison
        comparison = ModelComparison()
        
        # 1. Train Baseline Model
        print("\n" + "-"*80)
        print("Training RFM Baseline Model...")
        print("-"*80)
        
        baseline = RFMBaselineModel()
        baseline.fit(X_full_train, y_train)
        baseline_metrics = baseline.evaluate(X_full_test, y_test)
        baseline.print_performance()
        baseline.save_model()
        
        comparison.add_model_results(
            'RFM Baseline', baseline_metrics, y_test, baseline.predictions
        )
        
        # 2. Train Random Forest
        print("\n" + "-"*80)
        print("Training Random Forest Model...")
        print("-"*80)
        
        rf_config = self.config.get('models.random_forest')
        rf_model = RandomForestCLVModel(rf_config)
        rf_model.fit(X_train, y_train)
        rf_metrics = rf_model.evaluate(X_test, y_test)
        rf_model.print_performance()
        rf_model.plot_feature_importance()
        rf_model.save_model()
        
        comparison.add_model_results(
            'Random Forest', rf_metrics, y_test, rf_model.predict(X_test)
        )
        
        # 3. Train XGBoost
        print("\n" + "-"*80)
        print("Training XGBoost Model...")
        print("-"*80)
        
        xgb_config = self.config.get('models.xgboost')
        xgb_model = XGBoostCLVModel(xgb_config)
        xgb_model.fit(X_train_ml, y_train_ml, eval_set=(X_val, y_val))
        xgb_metrics = xgb_model.evaluate(X_test, y_test)
        xgb_model.print_performance()
        xgb_model.plot_feature_importance()
        xgb_model.save_model()
        
        comparison.add_model_results(
            'XGBoost', xgb_metrics, y_test, xgb_model.predict(X_test)
        )
        
        self.logger.info(" All models trained")
        
        return comparison
    
    def run_model_comparison(self, comparison: ModelComparison) -> None:
        """Step 5: Compare all models and generate reports"""
        print("\n" + "="*80)
        print("STEP 5: MODEL COMPARISON & REPORTING")
        print("="*80)
        
        self.logger.info("Generating comparison reports...")
        
        # Create comparison table
        comparison.create_comparison_table()
        
        # Print summary
        comparison.print_summary()
        
        # Generate visualizations
        comparison.plot_model_comparison()
        comparison.plot_confusion_matrices()
        
        # Generate comprehensive report
        comparison.generate_report()
        
        self.logger.info(" Model comparison complete")
    
    def run_full_pipeline(self, skip_data_acquisition: bool = False) -> None:
        """
        Execute complete pipeline
        
        Args:
            skip_data_acquisition: Skip data download if already exists
        """
        print("\n" + "="*80)
        print("STARTING COMPLETE CLV PREDICTION PIPELINE")
        print("="*80)
        print(f"Project: {self.config.get('project.name')}")
        print(f"Author: {self.config.get('project.author')}")
        print(f"Supervisor: {self.config.get('project.supervisor')}")
        print("="*80)
        
        try:
            # Step 1: Data Acquisition
            if not skip_data_acquisition:
                self.run_data_acquisition()
            else:
                self.logger.info("Skipping data acquisition (already downloaded)")
            
            # Step 2: Data Preprocessing
            self.run_data_preprocessing()
            
            # Step 3: Feature Engineering
            self.run_feature_engineering()
            
            # Step 4: Model Training
            comparison = self.run_model_training()
            
            # Step 5: Model Comparison
            self.run_model_comparison(comparison)
            
            # Final Summary
            print("\n" + "="*80)
            print(" PIPELINE EXECUTION COMPLETE!")
            print("="*80)
            print("\n Output Locations:")
            print(f"  - Models: {self.config.get('outputs.models')}")
            print(f"  - Reports: {self.config.get('outputs.reports')}")
            print(f"  - Visualizations: {self.config.get('outputs.visualizations')}")
            print("\n Next Steps:")
            print("  1. Review model comparison report")
            print("  2. Check feature importance visualizations")
            print("  3. Run Streamlit dashboard: streamlit run streamlit_app/app.py")
            print("="*80 + "\n")
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='CLV Prediction Pipeline - Dissertation Project'
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip data acquisition (use existing data)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Initialize and run pipeline
    pipeline = CLVPredictionPipeline(config_path=args.config)
    pipeline.run_full_pipeline(skip_data_acquisition=args.skip_download)


if __name__ == "__main__":
    main()
