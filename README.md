# US Accidents Machine Learning Analysis

Complete machine learning analysis with 9 classification and regression models on the US Accidents dataset.

## Quick Start

```bash
# Option 1: Use launcher (recommended)
python launcher.py

# Option 2: CPU Version (scikit-learn)
python us_accidents_cpu.py

# Option 3: GPU Version (cuML - requires NVIDIA GPU)
python us_accidents_gpu.py
```

## Files

- **launcher.py** - Choose between GPU and CPU versions
- **us_accidents_cpu.py** - CPU version with all models (scikit-learn)
- **us_accidents_gpu.py** - GPU version with all models (cuML)
- **requirements.txt** - Python dependencies

## Classification Models

1. **Decision Tree Classifier** - Tree-based classification
2. **Logistic Regression** - Linear classification
3. **Support Vector Machine (SVM)** - Non-linear classification
4. **Naive Bayes** - Probabilistic classification
5. **Linear Discriminant Analysis (LDA)** - Dimensionality reduction + classification
6. **K-Nearest Neighbors (KNN)** - Instance-based learning with optimal K selection
7. **Ensemble Fusion** - Voting classifier combining LR, NB, LDA

## Regression Models

1. **Decision Tree Regressor** - Tree-based regression
2. **Linear Regression** - Linear regression
3. **Random Forest Regressor** - Ensemble regression
4. **K-Nearest Neighbors (KNN)** - Instance-based regression with optimal K selection

## Features

- **Interactive Menu**: Choose which models to run
- **GPU Acceleration**: Optional CUDA support for faster training
- **Automatic K Selection**: Finds optimal K for KNN (K=3 to 50)
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1, MSE, RMSE, R²
- **Visualizations**: Automatic comparison charts
- **Training Time Tracking**: See performance of each model

## Dataset

**Source**: [US Accidents Dataset - Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

**Features**:
- Temperature (°F)
- Humidity (%)
- Pressure (in)
- Visibility (mi)
- Wind Speed (mph)
- Precipitation (in)
- Severity (Target: 1-4)

**Size**: 5.4M+ samples, 80-20 train-test split

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle
# Place US_Accidents_March23.csv in the same directory
```

## Usage

### CPU Version (Recommended)
```bash
python us_accidents_cpu.py
```

Menu options:
- Load data
- Run individual classification models (2-8)
- Run individual regression models (9-12)
- Run all models at once (13)
- View results summary (14)
- Generate visualizations (15)

### GPU Version (NVIDIA GPU required)
```bash
python us_accidents_gpu.py
```

Same menu as CPU version but with GPU acceleration.

### Using Launcher
```bash
python launcher.py
```

Choose between GPU and CPU versions interactively.

## Output

- Console output with detailed metrics
- **us_accidents_analysis_cpu.png** - Comparison charts (CPU version)
- **us_accidents_analysis_gpu.png** - Comparison charts (GPU version)

## Metrics

### Classification
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction correctness
- **Recall**: Positive case coverage
- **F1-Score**: Harmonic mean of precision and recall

### Regression
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **R² Score**: Coefficient of determination (0-1)

## Performance

- **CPU Version**: Uses scikit-learn (works on any system)
- **GPU Version**: Uses cuML (10-100x faster with NVIDIA GPU)
- **Data**: 5.4M samples, 80-20 split, standardized features

## Requirements

### CPU Version
- Python 3.8+
- pandas, numpy, scikit-learn, matplotlib, seaborn

### GPU Version
- NVIDIA GPU with CUDA support
- CUDA Toolkit 11.x
- cuML, cuPy

## Notes

- Features are standardized using StandardScaler
- Stratified train-test split maintains class distribution
- KNN optimal K tested from 3 to 50 (step 2)
- All models use random_state=42 for reproducibility
