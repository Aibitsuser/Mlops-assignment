"""
MLflow Experiment Tracking for California Housing Project

This script demonstrates MLflow integration for:
1. Tracking experiments with parameters and metrics
2. Logging models and artifacts
3. Registering the best model
4. Comparing different model configurations
"""

import sys
import os
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

# Add src to path
sys.path.append('src')

from data.load_data import load_processed_data

def setup_mlflow():
    """Setup MLflow tracking."""
    # Set the tracking URI (local filesystem)
    mlflow.set_tracking_uri("file:./mlruns")
    
    # Set the experiment name
    mlflow.set_experiment("california_housing_regression")
    
    print("MLflow setup completed:")
    print(f"  Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"  Experiment: california_housing_regression")
    print()

def train_linear_regression_with_mlflow(X_train, y_train, X_test, y_test):
    """Train Linear Regression with MLflow tracking."""
    with mlflow.start_run(run_name="linear_regression"):
        # Log parameters
        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        # Log feature importance (coefficients)
        feature_names = X_train.columns.tolist()
        coefficients = pd.DataFrame({
            'feature': feature_names,
            'coefficient': model.coef_
        })
        coefficients.to_csv("linear_regression_coefficients.csv", index=False)
        mlflow.log_artifact("linear_regression_coefficients.csv")
        
        print(f"Linear Regression - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return model, r2

def train_ridge_regression_with_mlflow(X_train, y_train, X_test, y_test, alpha=1.0):
    """Train Ridge Regression with MLflow tracking."""
    with mlflow.start_run(run_name=f"ridge_regression_alpha_{alpha}"):
        # Log parameters
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        
        # Train model
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Ridge Regression (α={alpha}) - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return model, r2

def train_lasso_regression_with_mlflow(X_train, y_train, X_test, y_test, alpha=0.1):
    """Train Lasso Regression with MLflow tracking."""
    with mlflow.start_run(run_name=f"lasso_regression_alpha_{alpha}"):
        # Log parameters
        mlflow.log_param("model_type", "Lasso")
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        
        # Train model
        model = Lasso(alpha=alpha)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Lasso Regression (α={alpha}) - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return model, r2

def train_decision_tree_with_mlflow(X_train, y_train, X_test, y_test, max_depth=10):
    """Train Decision Tree with MLflow tracking."""
    with mlflow.start_run(run_name=f"decision_tree_depth_{max_depth}"):
        # Log parameters
        mlflow.log_param("model_type", "DecisionTreeRegressor")
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("min_samples_split", 5)
        mlflow.log_param("min_samples_leaf", 2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)
        
        # Train model
        model = DecisionTreeRegressor(
            max_depth=max_depth,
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
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Decision Tree (depth={max_depth}) - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return model, r2

def train_random_forest_with_mlflow(X_train, y_train, X_test, y_test, n_estimators=100, max_depth=10):
    """Train Random Forest with MLflow tracking."""
    with mlflow.start_run(run_name=f"random_forest_estimators_{n_estimators}_depth_{max_depth}"):
        # Log parameters
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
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
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        # Log feature importance
        feature_names = X_train.columns.tolist()
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        feature_importance.to_csv("random_forest_feature_importance.csv", index=False)
        mlflow.log_artifact("random_forest_feature_importance.csv")
        
        print(f"Random Forest (estimators={n_estimators}, depth={max_depth}) - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return model, r2

def train_svr_with_mlflow(X_train, y_train, X_test, y_test, C=1.0, gamma='scale'):
    """Train SVR with MLflow tracking."""
    with mlflow.start_run(run_name=f"svr_C_{C}_gamma_{gamma}"):
        # Log parameters
        mlflow.log_param("model_type", "SVR")
        mlflow.log_param("C", C)
        mlflow.log_param("gamma", gamma)
        mlflow.log_param("kernel", "rbf")
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        
        # Train model
        model = SVR(kernel='rbf', C=C, gamma=gamma)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"SVR (C={C}, gamma={gamma}) - R²: {r2:.4f}, RMSE: {rmse:.4f}")
        
        return model, r2

def register_best_model(best_model_name, best_model, best_r2):
    """Register the best model in MLflow Model Registry."""
    try:
        # Register the model
        mlflow.sklearn.log_model(
            best_model,
            "model",
            registered_model_name=f"california_housing_{best_model_name.lower().replace(' ', '_')}"
        )
        
        print(f"\n🏆 Best model registered: {best_model_name}")
        print(f"   R² Score: {best_r2:.4f}")
        print(f"   Model name: california_housing_{best_model_name.lower().replace(' ', '_')}")
        
    except Exception as e:
        print(f"Error registering model: {e}")

def main():
    """Main function to run MLflow experiments."""
    print("=" * 70)
    print("MLflow Experiment Tracking - California Housing Regression")
    print("=" * 70)
    
    # Setup MLflow
    setup_mlflow()
    
    # Load data
    print("Loading processed data...")
    X_train, X_test, y_train, y_test, scaler = load_processed_data()
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print()
    
    # Track experiments
    print("Starting experiments...")
    print("-" * 50)
    
    models_results = {}
    
    # Linear Regression
    model, r2 = train_linear_regression_with_mlflow(X_train, y_train, X_test, y_test)
    models_results["Linear Regression"] = (model, r2)
    
    # Ridge Regression with different alphas
    for alpha in [0.1, 1.0, 10.0]:
        model, r2 = train_ridge_regression_with_mlflow(X_train, y_train, X_test, y_test, alpha)
        models_results[f"Ridge Regression (α={alpha})"] = (model, r2)
    
    # Lasso Regression with different alphas
    for alpha in [0.01, 0.1, 1.0]:
        model, r2 = train_lasso_regression_with_mlflow(X_train, y_train, X_test, y_test, alpha)
        models_results[f"Lasso Regression (α={alpha})"] = (model, r2)
    
    # Decision Tree with different depths
    for depth in [5, 10, 15]:
        model, r2 = train_decision_tree_with_mlflow(X_train, y_train, X_test, y_test, depth)
        models_results[f"Decision Tree (depth={depth})"] = (model, r2)
    
    # Random Forest with different configurations
    for n_estimators in [50, 100, 200]:
        for max_depth in [5, 10]:
            model, r2 = train_random_forest_with_mlflow(X_train, y_train, X_test, y_test, n_estimators, max_depth)
            models_results[f"Random Forest (estimators={n_estimators}, depth={max_depth})"] = (model, r2)
    
    # SVR with different parameters
    for C in [0.1, 1.0, 10.0]:
        for gamma in ['scale', 'auto']:
            model, r2 = train_svr_with_mlflow(X_train, y_train, X_test, y_test, C, gamma)
            models_results[f"SVR (C={C}, gamma={gamma})"] = (model, r2)
    
    # Find best model
    print("\n" + "=" * 70)
    print("Experiment Results Summary")
    print("=" * 70)
    
    best_model_name = None
    best_model = None
    best_r2 = -float('inf')
    
    print(f"{'Model':<50} {'R² Score':<10}")
    print("-" * 70)
    
    for model_name, (model, r2) in models_results.items():
        print(f"{model_name:<50} {r2:<10.4f}")
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = model_name
    
    print("-" * 70)
    print(f"🏆 Best Model: {best_model_name}")
    print(f"   R² Score: {best_r2:.4f}")
    
    # Register best model
    print("\nRegistering best model...")
    register_best_model(best_model_name, best_model, best_r2)
    
    print("\n" + "=" * 70)
    print("MLflow Experiment Tracking Completed!")
    print("=" * 70)
    print("\nTo view results:")
    print("1. Start MLflow UI: mlflow ui")
    print("2. Open browser: http://localhost:5000")
    print("3. Navigate to the 'california_housing_regression' experiment")

if __name__ == "__main__":
    main() 