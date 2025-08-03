"""
Start MLflow UI for experiment visualization.
"""

import subprocess
import sys
import os
from pathlib import Path

def check_mlflow_installation():
    """Check if MLflow is installed."""
    try:
        import mlflow
        print("✓ MLflow is installed")
        return True
    except ImportError:
        print("✗ MLflow is not installed. Please run: pip install mlflow")
        return False

def check_mlruns_directory():
    """Check if mlruns directory exists."""
    mlruns_path = Path("mlruns")
    if mlruns_path.exists():
        print("✓ MLruns directory found")
        return True
    else:
        print("✗ MLruns directory not found. Please run experiments first.")
        return False

def start_mlflow_ui():
    """Start MLflow UI."""
    try:
        print("\n" + "=" * 60)
        print("Starting MLflow UI...")
        print("=" * 60)
        
        # Start MLflow UI
        process = subprocess.Popen(
            ["mlflow", "ui"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        print("MLflow UI is starting...")
        print("\n📊 Access Instructions:")
        print("1. Open your web browser")
        print("2. Go to: http://localhost:5000")
        print("3. Navigate to the 'california_housing_regression' experiment")
        print("4. Explore the 22 experiment runs")
        print("5. Check the Model Registry for the registered model")
        
        print("\n🔍 What you can explore:")
        print("  • Compare all 22 model experiments")
        print("  • View hyperparameter impact on performance")
        print("  • Analyze metrics (RMSE, MAE, R²) across runs")
        print("  • Download model artifacts")
        print("  • Check the registered Random Forest model")
        
        print("\n⏹️  To stop the UI: Press Ctrl+C")
        
        # Wait for the process
        process.wait()
        
    except KeyboardInterrupt:
        print("\n🛑 MLflow UI stopped by user")
    except Exception as e:
        print(f"Error starting MLflow UI: {e}")

def main():
    """Main function."""
    print("MLflow UI Launcher")
    print("=" * 60)
    
    # Check prerequisites
    if not check_mlflow_installation():
        return
    
    if not check_mlruns_directory():
        print("\nTo create experiments, run:")
        print("  python mlflow_experiments.py")
        return
    
    # Start UI
    start_mlflow_ui()

if __name__ == "__main__":
    main() 