

import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    precision_recall_fscore_support
)

class ModelComparison:
    """Compare multiple CLV prediction models"""
    
    def __init__(self):
        """Initialize model comparison"""
        self.results = {}
        self.comparison_df = None
    
    def add_model_results(self, model_name: str, metrics: Dict[str, float],
                         y_true: pd.Series, y_pred: np.ndarray) -> None:
        """
        Add model results for comparison
        
        Args:
            model_name: Name of the model
            metrics: Dictionary of performance metrics
            y_true: True labels
            y_pred: Predicted labels
        """
        self.results[model_name] = {
            'metrics': metrics,
            'y_true': y_true,
            'y_pred': y_pred
        }
        
        logging.info(f" Results added for {model_name}")
    
    def create_comparison_table(self) -> pd.DataFrame:
        """
        Create comparison table of all models
        
        Returns:
            DataFrame with model comparison
        """
        if not self.results:
            logging.warning("No model results available")
            return None
        
        # Extract metrics for all models
        comparison_data = []
        
        for model_name, data in self.results.items():
            metrics = data['metrics']
            row = {'Model': model_name}
            row.update(metrics)
            comparison_data.append(row)
        
        self.comparison_df = pd.DataFrame(comparison_data)
        
        # Reorder columns
        cols_order = ['Model', 'accuracy', 'precision_weighted', 
                     'recall_weighted', 'f1_weighted', 'roc_auc_ovr']
        
        # Only include columns that exist
        cols_order = [col for col in cols_order if col in self.comparison_df.columns]
        other_cols = [col for col in self.comparison_df.columns if col not in cols_order]
        
        self.comparison_df = self.comparison_df[cols_order + other_cols]
        
        logging.info(" Comparison table created")
        return self.comparison_df
    
    def calculate_improvement(self, baseline_model: str = 'RFM Baseline') -> pd.DataFrame:
        """
        Calculate improvement over baseline
        
        Args:
            baseline_model: Name of baseline model
        
        Returns:
            DataFrame with improvement percentages
        """
        if self.comparison_df is None:
            self.create_comparison_table()
        
        # Get baseline metrics
        baseline_row = self.comparison_df[
            self.comparison_df['Model'] == baseline_model
        ]
        
        if baseline_row.empty:
            logging.warning(f"Baseline model '{baseline_model}' not found")
            return None
        
        # Calculate improvement
        improvement_data = []
        
        for _, row in self.comparison_df.iterrows():
            if row['Model'] == baseline_model:
                continue
            
            improvement = {}
            improvement['Model'] = row['Model']
            
            for col in ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']:
                if col in row:
                    baseline_val = baseline_row[col].values[0]
                    model_val = row[col]
                    improvement[f'{col}_improvement_%'] = (
                        ((model_val - baseline_val) / baseline_val) * 100
                    ).round(2)
            
            improvement_data.append(improvement)
        
        improvement_df = pd.DataFrame(improvement_data)
        
        logging.info(" Improvement calculations complete")
        return improvement_df
    
    def plot_model_comparison(self, output_path: str = "outputs/visualizations") -> None:
        """
        Plot model comparison charts
        
        Args:
            output_path: Output directory for plots
        """
        if self.comparison_df is None:
            self.create_comparison_table()
        
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Metrics to plot
        metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        metrics = [m for m in metrics if m in self.comparison_df.columns]
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(self.comparison_df))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            offset = width * (i - len(metrics)/2 + 0.5)
            ax.bar(x + offset, self.comparison_df[metric], width, 
                  label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.comparison_df['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.0])
        
        plt.tight_layout()
        plt.savefig(output_path / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f" Comparison plot saved to {output_path}")
    
    def plot_confusion_matrices(self, output_path: str = "outputs/visualizations") -> None:
        """
        Plot confusion matrices for all models
        
        Args:
            output_path: Output directory for plots
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        n_models = len(self.results)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, data) in enumerate(self.results.items()):
            y_true = data['y_true']
            y_pred = data['y_pred']
            
            # Create confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            
            # Get unique labels
            labels = sorted(y_true.unique())
            
            # Plot
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=labels, yticklabels=labels, ax=axes[idx])
            axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontweight='bold')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(output_path / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f" Confusion matrices saved to {output_path}")
    
    def generate_report(self, output_path: str = "outputs/reports") -> None:
        """
        Generate comprehensive comparison report
        
        Args:
            output_path: Output directory for report
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        report_file = output_path / 'model_comparison_report.txt'
        
        with open(report_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("CLV PREDICTION MODEL COMPARISON REPORT\n")
            f.write("Dissertation: Predictive Analytics for E-commerce Customer Lifetime Value\n")
            f.write("="*80 + "\n\n")
            
            # Overall comparison
            f.write("1. OVERALL MODEL COMPARISON\n")
            f.write("-"*80 + "\n")
            f.write(self.comparison_df.to_string(index=False))
            f.write("\n\n")
            
            # Improvement over baseline
            f.write("2. IMPROVEMENT OVER BASELINE (RFM)\n")
            f.write("-"*80 + "\n")
            improvement_df = self.calculate_improvement()
            if improvement_df is not None:
                f.write(improvement_df.to_string(index=False))
            f.write("\n\n")
            
            # Best model
            best_model_idx = self.comparison_df['accuracy'].idxmax()
            best_model = self.comparison_df.loc[best_model_idx, 'Model']
            best_accuracy = self.comparison_df.loc[best_model_idx, 'accuracy']
            
            f.write("3. BEST PERFORMING MODEL\n")
            f.write("-"*80 + "\n")
            f.write(f"Model: {best_model}\n")
            f.write(f"Accuracy: {best_accuracy:.4f}\n")
            f.write("\n\n")
            
            # Detailed metrics per model
            f.write("4. DETAILED METRICS PER MODEL\n")
            f.write("-"*80 + "\n")
            
            for model_name, data in self.results.items():
                f.write(f"\n{model_name}:\n")
                f.write("-"*40 + "\n")
                
                y_true = data['y_true']
                y_pred = data['y_pred']
                
                report = classification_report(y_true, y_pred)
                f.write(report)
                f.write("\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        logging.info(f" Report saved to {report_file}")
        
        # Also save as JSON
        json_file = output_path / 'model_metrics.json'
        json_data = {
            model_name: data['metrics'] 
            for model_name, data in self.results.items()
        }
        
        with open(json_file, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        logging.info(f" Metrics saved to {json_file}")
    
    def print_summary(self) -> None:
        """Print summary of model comparison"""
        if self.comparison_df is None:
            self.create_comparison_table()
        
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        print("\nAll Models Performance:")
        print("-"*80)
        print(self.comparison_df.to_string(index=False))
        
        # Best model
        best_model_idx = self.comparison_df['accuracy'].idxmax()
        best_model = self.comparison_df.loc[best_model_idx, 'Model']
        best_accuracy = self.comparison_df.loc[best_model_idx, 'accuracy']
        
        print(f"\n Best Model: {best_model} (Accuracy: {best_accuracy:.4f})")
        
        # Improvement
        improvement_df = self.calculate_improvement()
        if improvement_df is not None and not improvement_df.empty:
            print("\nImprovement over RFM Baseline:")
            print("-"*80)
            print(improvement_df.to_string(index=False))
        
        print("\n" + "="*80 + "\n")


def main():
    """Main execution function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n Model Evaluation and Comparison...\n")
    
    # This is a placeholder - actual comparison would load trained models
    # and evaluate them on the test set
    
    print("This module is designed to be used after training all models.")
    print("See main_pipeline.py for complete workflow.\n")


if __name__ == "__main__":
    main()
