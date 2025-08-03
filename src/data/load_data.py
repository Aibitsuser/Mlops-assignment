"""
Data loading and preprocessing for California Housing dataset.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
from pathlib import Path

def load_california_housing():
    """
    Load the California Housing dataset from sklearn.
    
    Returns:
        tuple: (X, y) where X is features and y is target
    """
    print("Loading California Housing dataset...")
    housing = fetch_california_housing()
    
    # Convert to pandas DataFrame for easier manipulation
    X = pd.DataFrame(housing.data, columns=housing.feature_names)
    y = pd.Series(housing.target, name='target')
    
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target variable: {y.name}")
    print(f"Feature names: {list(X.columns)}")
    
    return X, y

def preprocess_data(X, y, test_size=0.2, random_state=42):
    """
    Preprocess the California Housing dataset.
    
    Args:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target variable
        test_size (float): Proportion of test set
        random_state (int): Random seed for reproducibility
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    print("Preprocessing data...")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames with original column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def save_processed_data(X_train, X_test, y_train, y_test, scaler, output_dir="data/processed"):
    """
    Save processed data to disk.
    
    Args:
        X_train, X_test, y_train, y_test: Processed data
        scaler: Fitted scaler
        output_dir (str): Directory to save processed data
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save data
    X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
    X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)
    
    # Save scaler
    joblib.dump(scaler, f"{output_dir}/scaler.joblib")
    
    print(f"Processed data saved to {output_dir}")

def load_processed_data(data_dir="data/processed"):
    """
    Load processed data from disk.
    
    Args:
        data_dir (str): Directory containing processed data
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    X_train = pd.read_csv(f"{data_dir}/X_train.csv")
    X_test = pd.read_csv(f"{data_dir}/X_test.csv")
    y_train = pd.read_csv(f"{data_dir}/y_train.csv")['target']
    y_test = pd.read_csv(f"{data_dir}/y_test.csv")['target']
    scaler = joblib.load(f"{data_dir}/scaler.joblib")
    
    return X_train, X_test, y_train, y_test, scaler

def main():
    """Main function to load, preprocess, and save the dataset."""
    print("=" * 50)
    print("California Housing Dataset Pipeline")
    print("=" * 50)
    
    # Load raw data
    X, y = load_california_housing()
    
    # Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)
    
    # Save processed data
    save_processed_data(X_train, X_test, y_train, y_test, scaler)
    
    print("\nDataset pipeline completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main() 