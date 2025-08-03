"""
Model Summary for California Housing Dataset
"""

import os
import joblib
from pathlib import Path

def load_model_metrics(models_dir="models"):
    """Load and display metrics for all trained models."""
    print("=" * 70)
    print("California Housing Model Performance Summary")
    print("=" * 70)
    
    # Find all model files
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.joblib')]
    
    results = []
    
    for model_file in model_files:
        model_name = model_file.replace('.joblib', '').replace('_', ' ').title()
        metrics_file = model_file.replace('.joblib', '_metrics.txt')
        metrics_path = os.path.join(models_dir, metrics_file)
        
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics_text = f.read()
                
            # Parse metrics
            metrics = {}
            for line in metrics_text.split('\n'):
                if ':' in line and '=' not in line:
                    key, value = line.split(':', 1)
                    try:
                        metrics[key.strip()] = float(value.strip())
                    except:
                        pass
            
            if metrics:
                results.append((model_name, metrics))
    
    # Sort by R² score (descending)
    results.sort(key=lambda x: x[1].get('R2', 0), reverse=True)
    
    # Display results
    print(f"{'Model':<25} {'RMSE':<10} {'MAE':<10} {'R²':<10}")
    print("-" * 70)
    
    for model_name, metrics in results:
        rmse = metrics.get('RMSE', 0)
        mae = metrics.get('MAE', 0)
        r2 = metrics.get('R2', 0)
        print(f"{model_name:<25} {rmse:<10.4f} {mae:<10.4f} {r2:<10.4f}")
    
    print("-" * 70)
    
    # Show best model
    if results:
        best_model, best_metrics = results[0]
        print(f"\n🏆 Best performing model: {best_model}")
        print(f"   R² Score: {best_metrics.get('R2', 0):.4f}")
        print(f"   RMSE: {best_metrics.get('RMSE', 0):.4f}")
        print(f"   MAE: {best_metrics.get('MAE', 0):.4f}")
    
    print("\n" + "=" * 70)
    print("Model Files Available:")
    print("=" * 70)
    
    for model_file in sorted(model_files):
        model_name = model_file.replace('.joblib', '').replace('_', ' ').title()
        file_size = os.path.getsize(os.path.join(models_dir, model_file))
        print(f"  {model_name}: {model_file} ({file_size:,} bytes)")
    
    print("\n" + "=" * 70)

def main():
    """Main function."""
    load_model_metrics()

if __name__ == "__main__":
    main() 