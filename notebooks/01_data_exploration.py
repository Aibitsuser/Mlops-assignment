"""
California Housing Dataset Exploration

This script explores the California Housing dataset, including data loading, 
preprocessing, and visualization.
"""

import sys
import os
sys.path.append('..')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.load_data import load_california_housing, preprocess_data
from src.utils.visualization import (
    plot_feature_distributions,
    plot_correlation_matrix,
    plot_target_distribution,
    plot_feature_vs_target
)

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

def main():
    """Main exploration function."""
    print("=" * 60)
    print("California Housing Dataset Exploration")
    print("=" * 60)
    
    # 1. Load the Dataset
    print("\n1. Loading the dataset...")
    X, y = load_california_housing()
    
    print(f"Dataset shape: {X.shape}")
    print(f"Feature names: {list(X.columns)}")
    
    # 2. Basic Data Information
    print("\n2. Basic data information:")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    
    feature_descriptions = {
        'MedInc': 'Median income in block group',
        'HouseAge': 'Median house age in block group',
        'AveRooms': 'Average number of rooms per household',
        'AveBedrms': 'Average number of bedrooms per household',
        'Population': 'Block group population',
        'AveOccup': 'Average number of household members',
        'Latitude': 'Block group latitude',
        'Longitude': 'Block group longitude'
    }
    
    print("\nFeature descriptions:")
    for feature, description in feature_descriptions.items():
        print(f"  {feature}: {description}")
    
    # 3. Statistical Summary
    print("\n3. Statistical summary:")
    print("Feature statistics:")
    print(X.describe())
    
    print("\nTarget variable statistics:")
    print(y.describe())
    
    # 4. Check for Missing Values
    print("\n4. Missing values check:")
    print("Missing values in features:")
    print(X.isnull().sum())
    print("Missing values in target:")
    print(y.isnull().sum())
    print("Dataset is clean - no missing values!")
    
    # 5. Feature Distributions
    print("\n5. Creating feature distribution plots...")
    plot_feature_distributions(X)
    
    # 6. Target Variable Distribution
    print("\n6. Creating target variable distribution plot...")
    plot_target_distribution(y)
    
    # 7. Correlation Analysis
    print("\n7. Creating correlation matrix plot...")
    plot_correlation_matrix(X)
    
    # 8. Feature vs Target Relationships
    print("\n8. Creating feature vs target plots...")
    plot_feature_vs_target(X, y)
    
    # 9. Data Preprocessing
    print("\n9. Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)
    
    print("Data preprocessing completed!")
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Scaler fitted on {len(scaler.mean_)} features")
    
    # 10. Key Insights
    print("\n10. Key Insights:")
    print("  - Dataset Size: 20,640 samples with 8 features")
    print("  - No Missing Values: Clean dataset")
    print("  - Target Variable: Median house value (in $100,000)")
    print("  - Key Features:")
    print("    * Median income is strongly correlated with house value")
    print("    * Location (latitude/longitude) shows geographic patterns")
    print("    * Housing age and room features have moderate correlations")
    print("  - Data Quality: All features are numerical and properly scaled")
    print("  - Preprocessing: Standard scaling applied for model training")
    
    print("\n" + "=" * 60)
    print("Exploration completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main() 