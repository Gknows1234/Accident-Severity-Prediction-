# US Accidents ML Analysis - Project Summary

## Overview

Complete machine learning analysis system for the US Accidents dataset with 11 models (7 classification + 4 regression) and interactive menu selection.

## Main Files (Use These)

### 1. **launcher.py** - START HERE
Interactive launcher to choose between GPU and CPU versions.
```bash
python launcher.py
```

### 2. **us_accidents_cpu.py** - CPU Version
All models using scikit-learn (works on any system).
```bash
python us_accidents_cpu.py
```

### 3. **us_accidents_gpu.py** - GPU Version
All models using cuML (requires NVIDIA GPU with CUDA).
```bash
python us_accidents_gpu.py
```

## Classification Models (7)

1. **Decision Tree Classifier** - Tree-based, interpretable
2. **Logistic Regression** - Linear, fast baseline
3. **Support Vector Machine (SVM)** - Non-linear, RBF kernel
4. **Naive Bayes** - Probabilistic, very fast
5. **Linear Discriminant Analysis (LDA)** - Dimensionality reduction
6. **K-Nearest Neighbors (KNN)** - Instance-based, optimal K auto-selected
7. **Ensemble Fusion** - Voting classifier (LR + NB + LDA)

## Regression Models (4)

1. **Decision Tree Regressor** - Tree-based regression
2. **Linear Regression** - Simple linear model
3. **Random Forest Regressor** - Ensemble regression
4. **K-Nearest Neighbors (KNN)** - Instance-based, optimal K auto-selected

## Features

✓ Interactive menu system
✓ GPU acceleration support (optional)
✓ Automatic optimal K selection for KNN (K=3 to 50)
✓ Comprehensive metrics (Accuracy, Precision, Recall, F1, MSE, RMSE, R²)
✓ Training time tracking
✓ Automatic visualizations
✓ Results summary

## Dataset

- **Source**: Kaggle US Accidents Dataset
- **File**: US_Accidents_March23.csv (3GB)
- **Samples**: 5.4M+ accident records
- **Features**: 6 (Temperature, Humidity, Pressure, Visibility, Wind Speed, Precipitation)
- **Target**: Severity (1-4)
- **Split**: 80% train, 20% test

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset from Kaggle
# Place US_Accidents_March23.csv in this directory

# 3. Run launcher
python launcher.py

# 4. Choose CPU or GPU version

# 5. Load data (option 1)

# 6. Run all models (option 13) or individual models (2-12)

# 7. View results (option 14)

# 8. Generate visualizations (option 15)
```

## Menu Options

```
1. Load Data
2-8. Classification Models (individual)
9-12. Regression Models (individual)
13. Run All Models
14. Show Results Summary
15. Generate Visualizations
16. Exit
```

## Output

- Console output with detailed metrics
- PNG visualization file with comparison charts
- Training time for each model
- Optimal K values for KNN models

## Performance

- **CPU Version**: Works on any system, slower
- **GPU Version**: 10-100x faster with NVIDIA GPU
- **Data Processing**: Automatic scaling and splitting
- **K Selection**: Automatic testing of K=3 to 50

## File Structure

```
python/
├── launcher.py                    # Main entry point
├── us_accidents_cpu.py            # CPU version (scikit-learn)
├── us_accidents_gpu.py            # GPU version (cuML)
├── requirements.txt               # Dependencies
├── README.md                      # Full documentation
├── SETUP_GUIDE.md                # Installation & usage guide
├── MODELS_GUIDE.md               # Model descriptions
├── PROJECT_SUMMARY.md            # This file
└── US_Accidents_March23.csv       # Dataset
```

## Deprecated Files (Can Delete)

These were used during development, not needed:
- us_accidents_analysis.py
- us_accidents_analysis_gpu.py
- us_accidents_interactive.py
- run_all_models.py
- run_all_advanced_models.py

## Installation

```bash
# Install all dependencies
pip install -r requirements.txt

# For GPU support (optional)
# Install CUDA Toolkit 11.x first, then:
# pip install cupy-cuda11x cuml rapids-singlenode
```

## Usage Examples

### Example 1: Run All Models
```
python launcher.py
→ Choose 1 (CPU)
→ Press 1 (Load Data)
→ Press 13 (Run All Models)
→ Press 14 (Show Results)
→ Press 15 (Visualize)
```

### Example 2: Run Individual Models
```
python us_accidents_cpu.py
→ Press 1 (Load Data)
→ Press 2 (Decision Tree)
→ Press 3 (Logistic Regression)
→ Press 7 (KNN)
→ Press 14 (Show Results)
```

### Example 3: GPU Version
```
python us_accidents_gpu.py
→ Press 1 (Load Data)
→ Press 13 (Run All Models) - Much faster!
→ Press 15 (Visualize)
```

## Metrics Explained

### Classification
- **Accuracy**: (TP+TN)/(Total) - Overall correctness
- **Precision**: TP/(TP+FP) - Positive prediction accuracy
- **Recall**: TP/(TP+FN) - Positive case coverage
- **F1-Score**: 2*(Precision*Recall)/(Precision+Recall) - Harmonic mean

### Regression
- **MSE**: Mean Squared Error - Average squared differences
- **RMSE**: √MSE - Error in original units
- **R² Score**: 0-1, higher is better - Variance explained

## Model Selection Guide

**Choose Decision Tree if**: You want interpretability and speed
**Choose Logistic Regression if**: You want a simple baseline
**Choose SVM if**: You have complex non-linear patterns
**Choose Naive Bayes if**: You want very fast training
**Choose LDA if**: You want dimensionality reduction
**Choose KNN if**: You want flexible local patterns
**Choose Ensemble if**: You want best accuracy

## Performance Tips

1. Use CPU version for quick testing
2. Use GPU version for full dataset (5.4M samples)
3. Run all models at once (option 13) for complete analysis
4. Check training time to see which models are fastest
5. Compare metrics to find best model for your use case

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Dataset not found | Download from Kaggle, place in directory |
| GPU not available | Use CPU version instead |
| Memory error | Use CPU version or reduce dataset |
| Slow performance | Use GPU version if available |
| Import errors | Run `pip install -r requirements.txt` |

## Next Steps

1. Run the launcher: `python launcher.py`
2. Choose CPU or GPU
3. Load data
4. Run all models
5. View results and visualizations
6. Analyze which model performs best
7. Experiment with individual models

## Support

- See README.md for full documentation
- See SETUP_GUIDE.md for installation help
- See MODELS_GUIDE.md for model descriptions

---

**Status**: Ready to use
**Models**: 11 (7 classification + 4 regression)
**Dataset**: 5.4M samples
**GPU Support**: Yes (optional)
**Last Updated**: 2025-11-24
