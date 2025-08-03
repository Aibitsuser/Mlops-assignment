"""
Load and use the registered MLflow model for predictions.
"""

import sys
import os
import mlflow
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.load_data import load_processed_data

def setup_mlflow():
    """Setup MLflow tracking."""
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("california_housing_regression")

def load_registered_model(model_name):
    """Load the registered model from MLflow."""
    try:
        # Load the model
        model = mlflow.sklearn.load_model(f"models:/{model_name}/latest")
        print(f"✓ Successfully loaded model: {model_name}")
        return model
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None

def make_predictions_with_registered_model(model, X_test, y_test=None):
    """Make predictions using the registered model."""
    print("\n" + "=" * 60)
    print("Making Predictions with Registered Model")
    print("=" * 60)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics if true values are provided
    if y_test is not None:
        from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  R²:   {r2:.4f}")
        print(f"  Predictions range: {y_pred.min():.2f} to {y_pred.max():.2f}")
    
    return y_pred

def predict_sample_data_with_registered_model(model, scaler):
    """Make predictions on sample data using the registered model."""
    print("\n" + "=" * 60)
    print("Sample Predictions with Registered Model")
    print("=" * 60)
    
    # Create sample data (representing typical California houses)
    sample_data = np.array([
        [8.3252, 41.0, 6.984127, 1.023810, 322.0, 2.555556, 37.88, -122.23],  # High value area
        [3.8750, 21.0, 6.238137, 0.972973, 2401.0, 2.109842, 37.86, -122.22], # Medium value area
        [2.8750, 15.0, 5.465517, 1.013889, 1500.0, 2.802469, 37.85, -122.24]  # Lower value area
    ])
    
    # Scale the sample data
    sample_scaled = scaler.transform(sample_data)
    
    print("Sample house data (before scaling):")
    feature_names = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
    for i, sample in enumerate(sample_data):
        print(f"House {i+1}:")
        for j, (name, value) in enumerate(zip(feature_names, sample)):
            print(f"  {name}: {value}")
        print()
    
    print("Predictions for sample houses:")
    print("-" * 40)
    
    predictions = model.predict(sample_scaled)
    for i, pred in enumerate(predictions):
        # Convert back to actual house values (in $100,000)
        house_value = pred * 100000
        print(f"House {i+1}: ${house_value:,.0f}")

def list_registered_models():
    """List all registered models."""
    try:
        client = mlflow.tracking.MlflowClient()
        registered_models = client.list_registered_models()
        
        print("Registered Models:")
        print("-" * 50)
        for model in registered_models:
            print(f"  Name: {model.name}")
            print(f"  Latest Version: {model.latest_versions[0].version if model.latest_versions else 'None'}")
            print(f"  Status: {model.latest_versions[0].status if model.latest_versions else 'None'}")
            print()
        
        return [model.name for model in registered_models]
    except Exception as e:
        print(f"Error listing registered models: {e}")
        return []

def main():
    """Main function to demonstrate registered model usage."""
    print("=" * 70)
    print("MLflow Registered Model Demo")
    print("=" * 70)
    
    # Setup MLflow
    setup_mlflow()
    
    # List registered models
    print("Checking registered models...")
    registered_models = list_registered_models()
    
    if not registered_models:
        print("No registered models found!")
        print("Please run mlflow_experiments.py first to register models.")
        return
    
    # Load the best registered model
    best_model_name = "california_housing_random_forest_(estimators=200,_depth=10)"
    
    print(f"Loading best model: {best_model_name}")
    model = load_registered_model(best_model_name)
    
    if model is None:
        print("Failed to load registered model!")
        return
    
    # Load test data for evaluation
    print("\nLoading test data...")
    X_train, X_test, y_train, y_test, scaler = load_processed_data()
    
    # Make predictions on test data
    predictions = make_predictions_with_registered_model(model, X_test, y_test)
    
    # Make predictions on sample data
    predict_sample_data_with_registered_model(model, scaler)
    
    print("\n" + "=" * 70)
    print("Registered Model Demo Completed!")
    print("=" * 70)
    print("\nThe registered model is ready for production use!")
    print("You can now use this model for real-time predictions.")

if __name__ == "__main__":
    main() 