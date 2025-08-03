"""
Main Pipeline Script for California Housing Project

This script runs the complete pipeline:
1. Load and preprocess the dataset
2. Train multiple models
3. Generate visualizations
4. Save results
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.load_data import load_california_housing, preprocess_data, save_processed_data
from models.train import train_models, save_models
from utils.visualization import (
    plot_feature_distributions,
    plot_correlation_matrix,
    plot_target_distribution,
    plot_feature_vs_target,
    plot_model_comparison,
    plot_predictions_vs_actual
)

def run_data_pipeline():
    """Run the data loading and preprocessing pipeline."""
    print("=" * 60)
    print("Step 1: Data Loading and Preprocessing")
    print("=" * 60)
    
    # Load raw data
    print("Loading California Housing dataset...")
    X, y = load_california_housing()
    
    # Preprocess data
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)
    
    # Save processed data
    print("Saving processed data...")
    save_processed_data(X_train, X_test, y_train, y_test, scaler)
    
    return X, y, X_train, X_test, y_train, y_test, scaler

def run_visualization_pipeline(X, y, X_train, X_test, y_train, y_test):
    """Run the visualization pipeline."""
    print("\n" + "=" * 60)
    print("Step 2: Data Visualization")
    print("=" * 60)
    
    # Create figures directory
    Path("notebooks/figures").mkdir(parents=True, exist_ok=True)
    
    print("Creating feature distribution plots...")
    plot_feature_distributions(X)
    
    print("Creating target distribution plot...")
    plot_target_distribution(y)
    
    print("Creating correlation matrix...")
    plot_correlation_matrix(X)
    
    print("Creating feature vs target plots...")
    plot_feature_vs_target(X, y)
    
    print("✓ All visualizations completed!")

def run_model_pipeline(X_train, X_test, y_train, y_test):
    """Run the model training pipeline."""
    print("\n" + "=" * 60)
    print("Step 3: Model Training")
    print("=" * 60)
    
    # Train models
    print("Training multiple regression models...")
    results = train_models(X_train, y_train, X_test, y_test)
    
    # Save models
    print("Saving trained models...")
    save_models(results)
    
    return results

def run_evaluation_pipeline(results, y_test):
    """Run the model evaluation pipeline."""
    print("\n" + "=" * 60)
    print("Step 4: Model Evaluation and Visualization")
    print("=" * 60)
    
    # Create model comparison plots
    print("Creating model comparison plots...")
    plot_model_comparison(results)
    
    # Create predictions vs actual plots
    print("Creating predictions vs actual plots...")
    predictions_dict = {name: result['predictions'] for name, result in results.items()}
    plot_predictions_vs_actual(y_test, predictions_dict)
    
    # Print final results
    print("\nFinal Model Performance Summary:")
    print("-" * 50)
    for name, result in results.items():
        metrics = result['metrics']
        print(f"{name}:")
        print(f"  RMSE: {metrics['RMSE']:.4f}")
        print(f"  MAE:  {metrics['MAE']:.4f}")
        print(f"  R²:   {metrics['R2']:.4f}")
        print()

def main():
    """Run the complete pipeline."""
    print("California Housing Regression Pipeline")
    print("=" * 60)
    print("This pipeline will:")
    print("1. Load and preprocess the California Housing dataset")
    print("2. Create data visualizations")
    print("3. Train multiple regression models")
    print("4. Evaluate and visualize model performance")
    print("=" * 60)
    
    try:
        # Step 1: Data Pipeline
        X, y, X_train, X_test, y_train, y_test, scaler = run_data_pipeline()
        
        # Step 2: Visualization Pipeline
        run_visualization_pipeline(X, y, X_train, X_test, y_train, y_test)
        
        # Step 3: Model Pipeline
        results = run_model_pipeline(X_train, X_test, y_train, y_test)
        
        # Step 4: Evaluation Pipeline
        run_evaluation_pipeline(results, y_test)
        
        print("\n" + "=" * 60)
        print("Pipeline completed successfully!")
        print("=" * 60)
        print("\nGenerated files:")
        print("  - data/processed/: Preprocessed data files")
        print("  - models/: Trained model files")
        print("  - notebooks/figures/: Visualization plots")
        print("\nNext steps:")
        print("  - Explore the notebooks/ directory for detailed analysis")
        print("  - Use the trained models for predictions")
        print("  - Optionally set up DVC: python setup_dvc.py")
        
    except Exception as e:
        print(f"\nError in pipeline: {e}")
        print("Please check the error and try again.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 