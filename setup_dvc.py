"""
DVC Setup Script for California Housing Project

This script sets up DVC for data versioning in the project.
Run this script if you want to use DVC for tracking data files.
"""

import subprocess
import os
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"✗ Error in {description}: {e}")
        print(f"Error output: {e.stderr}")
        return None

def setup_dvc():
    """Set up DVC for the project."""
    print("=" * 60)
    print("Setting up DVC for California Housing Project")
    print("=" * 60)
    
    # Check if DVC is installed
    print("\n1. Checking DVC installation...")
    try:
        import dvc
        print("✓ DVC is already installed")
    except ImportError:
        print("Installing DVC...")
        run_command("pip install dvc", "Installing DVC")
    
    # Initialize DVC
    print("\n2. Initializing DVC...")
    if not os.path.exists(".dvc"):
        run_command("dvc init", "Initializing DVC repository")
    else:
        print("✓ DVC already initialized")
    
    # Add data directories to DVC
    print("\n3. Adding data directories to DVC...")
    
    # Add raw data directory
    if os.path.exists("data/raw"):
        run_command("dvc add data/raw", "Adding raw data to DVC")
    else:
        print("Note: data/raw directory is empty, skipping DVC add")
    
    # Add processed data directory
    if os.path.exists("data/processed"):
        run_command("dvc add data/processed", "Adding processed data to DVC")
    else:
        print("Note: data/processed directory is empty, skipping DVC add")
    
    # Create .dvcignore file
    print("\n4. Creating .dvcignore file...")
    dvcignore_content = """# DVC ignore patterns
*.tmp
*.cache
__pycache__/
*.pyc
.ipynb_checkpoints/
"""
    
    with open(".dvcignore", "w") as f:
        f.write(dvcignore_content)
    print("✓ .dvcignore file created")
    
    # Create .gitignore entries for DVC
    print("\n5. Updating .gitignore for DVC...")
    gitignore_entries = """
# DVC
.dvc/tmp
.dvc/cache
"""
    
    # Check if entries already exist
    with open(".gitignore", "r") as f:
        gitignore_content = f.read()
    
    if "DVC" not in gitignore_content:
        with open(".gitignore", "a") as f:
            f.write(gitignore_entries)
        print("✓ .gitignore updated for DVC")
    else:
        print("✓ DVC entries already in .gitignore")
    
    print("\n" + "=" * 60)
    print("DVC Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run the data loading script: python src/data/load_data.py")
    print("2. Add DVC files to git: git add .dvc .dvcignore")
    print("3. Commit the changes: git commit -m 'Add DVC configuration'")
    print("\nTo track new data files:")
    print("  dvc add <file_or_directory>")
    print("  git add <file_or_directory>.dvc")
    print("  git commit -m 'Add new data'")

def main():
    """Main function."""
    if len(sys.argv) > 1 and sys.argv[1] == "--help":
        print("DVC Setup Script")
        print("Usage: python setup_dvc.py")
        print("This script sets up DVC for data versioning in the California Housing project.")
        return
    
    setup_dvc()

if __name__ == "__main__":
    main() 