# California Housing Regression Project

This project implements a machine learning pipeline for predicting housing prices using the California Housing dataset.

## Project Structure

```
Assignment/
├── data/
│   ├── raw/                 # Raw dataset files
│   ├── processed/           # Preprocessed data
│   └── .gitkeep
├── src/
│   ├── data/               # Data loading and preprocessing
│   ├── models/             # Model training and evaluation
│   └── utils/              # Utility functions
├── notebooks/              # Jupyter notebooks for exploration
├── config/                 # Configuration files
├── requirements.txt         # Python dependencies
├── .gitignore             # Git ignore file
└── README.md              # This file
```

## Setup Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Optional: Install DVC for data versioning:**
   ```bash
   pip install dvc
   dvc init
   ```

3. **Load and preprocess the dataset:**
   ```bash
   python src/data/load_data.py
   ```

## Dataset Information

The California Housing dataset contains information about housing prices in California. The target variable is the median house value for California districts, expressed in hundreds of thousands of dollars ($100,000).

### Features:
- Longitude
- Latitude
- Housing Median Age
- Total Rooms
- Total Bedrooms
- Population
- Households
- Median Income
- Median House Value (target)

## Usage

1. **Data Loading and Preprocessing:**
   ```python
   from src.data.load_data import load_california_housing
   X, y = load_california_housing()
   ```

2. **Model Training:**
   ```python
   from src.models.train import train_model
   model = train_model(X, y)
   ```

## DVC Integration (Optional)

If you want to use DVC for data versioning:

1. Initialize DVC:
   ```bash
   dvc init
   ```

2. Add data to DVC:
   ```bash
   dvc add data/raw/
   dvc add data/processed/
   ```

3. Commit DVC files:
   ```bash
   git add .dvc .dvcignore
   git commit -m "Add data to DVC"
   ``` 