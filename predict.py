"""
Prediction script for California Housing models.
"""

import sys
import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.load_data import load_processed_data

def load_trained_models(models_dir="models"):
    """Load all trained models."""
    models = {}
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.joblib')]
    
    for model_file in model_files:
        model_name = model_file.replace('.joblib', '').replace('_', ' ').title()
        model_path = os.path.join(models_dir, model_file)
        
        try:
            model = joblib.load(model_path)
            models[model_name] = model
            print(f"✓ Loaded {model_name}")
        except Exception as e:
            print(f"✗ Failed to load {model_name}: {e}")
    
    return models

def make_predictions(models, X_test, y_test=None):
    """Make predictions using all loaded models."""
    print("\n" + "=" * 60)
    print("Making Predictions")
    print("=" * 60)
    
    predictions = {}
    
    for model_name, model in models.items():
        try:
            # Make predictions
            y_pred = model.predict(X_test)
            predictions[model_name] = y_pred
            
            # Calculate metrics if true values are provided
            if y_test is not None:
                from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
                
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                print(f"{model_name}:")
                print(f"  RMSE: {rmse:.4f}")
                print(f"  MAE:  {mae:.4f}")
                print(f"  R²:   {r2:.4f}")
                print(f"  Predictions range: {y_pred.min():.2f} to {y_pred.max():.2f}")
                print()
            
        except Exception as e:
            print(f"✗ Error making predictions with {model_name}: {e}")
    
    return predictions

def predict_sample_data(models, scaler):
    """Make predictions on sample data."""
    print("\n" + "=" * 60)
    print("Sample Predictions")
    print("=" * 60)
    
    # Create sample data (representing a typical California house)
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
    
    for model_name, model in models.items():
        try:
            predictions = model.predict(sample_scaled)
            print(f"{model_name}:")
            for i, pred in enumerate(predictions):
                # Convert back to actual house values (in $100,000)
                house_value = pred * 100000
                print(f"  House {i+1}: ${house_value:,.0f}")
            print()
        except Exception as e:
            print(f"✗ Error with {model_name}: {e}")

def main():
    """Main function."""
    print("California Housing Prediction Demo")
    print("=" * 60)
    
    # Load models
    print("Loading trained models...")
    models = load_trained_models()
    
    if not models:
        print("No models found! Please train models first.")
        return
    
    # Load test data for evaluation
    print("\nLoading test data...")
    X_train, X_test, y_train, y_test, scaler = load_processed_data()
    
    # Make predictions on test data
    predictions = make_predictions(models, X_test, y_test)
    
    # Make predictions on sample data
    predict_sample_data(models, scaler)
    
    print("=" * 60)
    print("Prediction demo completed!")
    print("=" * 60)

if __name__ == "__main__":
    main() 