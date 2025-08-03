"""
Visualization utilities for California Housing dataset.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

def setup_plotting_style():
    """Set up consistent plotting style."""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12

def plot_feature_distributions(X, output_dir="notebooks/figures"):
    """
    Plot distributions of all features.
    
    Args:
        X (pd.DataFrame): Feature matrix
        output_dir (str): Directory to save plots
    """
    setup_plotting_style()
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    n_features = len(X.columns)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for i, feature in enumerate(X.columns):
        axes[i].hist(X[feature], bins=30, alpha=0.7, edgecolor='black')
        axes[i].set_title(f'Distribution of {feature}')
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel('Frequency')
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_distributions.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_correlation_matrix(X, output_dir="notebooks/figures"):
    """
    Plot correlation matrix of features.
    
    Args:
        X (pd.DataFrame): Feature matrix
        output_dir (str): Directory to save plots
    """
    setup_plotting_style()
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Calculate correlation matrix
    corr_matrix = X.corr()
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_target_distribution(y, output_dir="notebooks/figures"):
    """
    Plot distribution of target variable.
    
    Args:
        y (pd.Series): Target variable
        output_dir (str): Directory to save plots
    """
    setup_plotting_style()
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.hist(y, bins=50, alpha=0.7, edgecolor='black', color='skyblue')
    plt.title('Distribution of Median House Value')
    plt.xlabel('Median House Value ($100,000)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/target_distribution.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_vs_target(X, y, output_dir="notebooks/figures"):
    """
    Plot each feature vs target variable.
    
    Args:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target variable
        output_dir (str): Directory to save plots
    """
    setup_plotting_style()
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    n_features = len(X.columns)
    n_cols = 2
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6*n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for i, feature in enumerate(X.columns):
        axes[i].scatter(X[feature], y, alpha=0.5, s=20)
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel('Median House Value')
        axes[i].set_title(f'{feature} vs Target')
        axes[i].grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_vs_target.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_model_comparison(results, output_dir="notebooks/figures"):
    """
    Plot model performance comparison.
    
    Args:
        results (dict): Dictionary containing model results
        output_dir (str): Directory to save plots
    """
    setup_plotting_style()
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Extract metrics
    model_names = list(results.keys())
    rmse_scores = [results[name]['metrics']['RMSE'] for name in model_names]
    r2_scores = [results[name]['metrics']['R2'] for name in model_names]
    
    # Create comparison plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # RMSE comparison
    bars1 = ax1.bar(model_names, rmse_scores, color='lightcoral', alpha=0.7)
    ax1.set_title('Model RMSE Comparison')
    ax1.set_ylabel('RMSE')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, score in zip(bars1, rmse_scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{score:.4f}', ha='center', va='bottom')
    
    # R² comparison
    bars2 = ax2.bar(model_names, r2_scores, color='lightblue', alpha=0.7)
    ax2.set_title('Model R² Comparison')
    ax2.set_ylabel('R² Score')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, score in zip(bars2, r2_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_predictions_vs_actual(y_test, predictions_dict, output_dir="notebooks/figures"):
    """
    Plot predicted vs actual values for all models.
    
    Args:
        y_test (pd.Series): Actual test values
        predictions_dict (dict): Dictionary of model predictions
        output_dir (str): Directory to save plots
    """
    setup_plotting_style()
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    n_models = len(predictions_dict)
    n_cols = 2
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6*n_rows))
    axes = axes.flatten() if n_models > 1 else [axes]
    
    for i, (model_name, y_pred) in enumerate(predictions_dict.items()):
        axes[i].scatter(y_test, y_pred, alpha=0.5, s=20)
        
        # Add perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
        
        axes[i].set_xlabel('Actual Values')
        axes[i].set_ylabel('Predicted Values')
        axes[i].set_title(f'{model_name}: Predicted vs Actual')
        axes[i].grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(n_models, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/predictions_vs_actual.png", dpi=300, bbox_inches='tight')
    plt.show() 