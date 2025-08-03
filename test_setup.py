"""
Test Script for California Housing Project Setup

This script tests that all components are working correctly.
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.datasets import fetch_california_housing
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        import joblib
        print("✓ All required libraries imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("Please install required packages: pip install -r requirements.txt")
        return False

def test_data_loading():
    """Test data loading functionality."""
    print("\nTesting data loading...")
    
    try:
        # Add src to path
        sys.path.append('src')
        
        from data.load_data import load_california_housing
        X, y = load_california_housing()
        
        print(f"✓ Data loaded successfully")
        print(f"  - Features shape: {X.shape}")
        print(f"  - Target shape: {y.shape}")
        print(f"  - Feature names: {list(X.columns)}")
        
        return True
    except Exception as e:
        print(f"✗ Data loading error: {e}")
        return False

def test_directory_structure():
    """Test that the directory structure is correct."""
    print("\nTesting directory structure...")
    
    required_dirs = [
        "data/raw",
        "data/processed", 
        "src/data",
        "src/models",
        "src/utils",
        "notebooks",
        "config"
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"✗ Missing directories: {missing_dirs}")
        return False
    else:
        print("✓ All required directories exist")
        return True

def test_config_files():
    """Test that configuration files exist."""
    print("\nTesting configuration files...")
    
    required_files = [
        "requirements.txt",
        ".gitignore",
        "README.md",
        "config/config.yaml"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"✗ Missing files: {missing_files}")
        return False
    else:
        print("✓ All required files exist")
        return True

def test_python_files():
    """Test that Python source files exist."""
    print("\nTesting Python source files...")
    
    required_python_files = [
        "src/data/__init__.py",
        "src/data/load_data.py",
        "src/models/__init__.py", 
        "src/models/train.py",
        "src/utils/__init__.py",
        "src/utils/visualization.py"
    ]
    
    missing_files = []
    for file_path in required_python_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"✗ Missing Python files: {missing_files}")
        return False
    else:
        print("✓ All required Python files exist")
        return True

def main():
    """Run all tests."""
    print("=" * 60)
    print("California Housing Project Setup Test")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Directory Structure Test", test_directory_structure),
        ("Configuration Files Test", test_config_files),
        ("Python Files Test", test_python_files),
        ("Data Loading Test", test_data_loading)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
        else:
            print(f"  {test_name} failed")
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("🎉 All tests passed! The project is ready to use.")
        print("\nNext steps:")
        print("1. Run the data pipeline: python run_pipeline.py")
        print("2. Explore data: python notebooks/01_data_exploration.py")
        print("3. Optional: Set up DVC: python setup_dvc.py")
    else:
        print("❌ Some tests failed. Please fix the issues before proceeding.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 