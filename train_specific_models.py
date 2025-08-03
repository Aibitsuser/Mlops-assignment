"""
Train Linear Regression and Decision Tree models for California Housing dataset.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append('src')

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pandas as pd
import numpy as np
import joblib

from data.load_data import load_processed_data

def train_linear_regression(X_train, y_train, X_test, y_test):
    """Train Linear Regression model."""
    print("Training Linear Regression...")
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Linear Regression Results:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")
    print()
    
    return model, y_pred, {'RMSE': rmse, 'MAE': mae, 'R2': r2}

def train_decision_tree(X_train, y_train, X_test, y_test):
    """Train Decision Tree model."""
    print("Training Decision Tree...")
    
    # Create and train the model
    model = DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Decision Tree Results:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")
    print()
    
    return model, y_pred, {'RMSE': rmse, 'MAE': mae, 'R2': r2}

def save_models(models_dict, output_dir="models"):
    """Save trained models to disk."""
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save each model
    for name, (model, predictions, metrics) in models_dict.items():
        # Save model
        model_filename = f"{output_dir}/{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(model, model_filename)
        
        # Save metrics
        metrics_filename = f"{output_dir}/{name.lower().replace(' ', '_')}_metrics.txt"
        with open(metrics_filename, 'w') as f:
            f.write(f"Model: {name}\n")
            f.write("=" * 30 + "\n")
            for metric, value in metrics.items():
                f.write(f"{metric}: {value:.4f}\n")
    
    print(f"Models saved to {output_dir}")

def main():
    """Main function to train Linear Regression and Decision Tree models."""
    print("=" * 60)
    print("Training Linear Regression and Decision Tree Models")
    print("=" * 60)
    
    # Load processed data
    print("Loading processed data...")
    X_train, X_test, y_train, y_test, scaler = load_processed_data()
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print()
    
    # Train models
    models = {}
    
    # Train Linear Regression
    lr_model, lr_pred, lr_metrics = train_linear_regression(X_train, y_train, X_test, y_test)
    models['Linear Regression'] = (lr_model, lr_pred, lr_metrics)
    
    # Train Decision Tree
    dt_model, dt_pred, dt_metrics = train_decision_tree(X_train, y_train, X_test, y_test)
    models['Decision Tree'] = (dt_model, dt_pred, dt_metrics)
    
    # Save models
    print("Saving models...")
    save_models(models)
    
    # Print comparison
    print("Model Comparison:")
    print("-" * 50)
    print(f"{'Model':<20} {'RMSE':<10} {'MAE':<10} {'R²':<10}")
    print("-" * 50)
    for name, (model, predictions, metrics) in models.items():
        print(f"{name:<20} {metrics['RMSE']:<10.4f} {metrics['MAE']:<10.4f} {metrics['R2']:<10.4f}")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    # Determine best model
    best_model = max(models.items(), key=lambda x: x[1][2]['R2'])
    print(f"\nBest performing model: {best_model[0]} (R² = {best_model[1][2]['R2']:.4f})")

if __name__ == "__main__":
    main() 