# Setup and Usage Guide

## Project Structure

```
python/
├── launcher.py                    # Main entry point (choose GPU or CPU)
├── us_accidents_cpu.py            # CPU version (scikit-learn)
├── us_accidents_gpu.py            # GPU version (cuML)
├── requirements.txt               # Python dependencies
├── US_Accidents_March23.csv       # Dataset (download from Kaggle)
├── README.md                      # Project documentation
└── SETUP_GUIDE.md                # This file
```

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- pandas: Data manipulation
- numpy: Numerical computing
- scikit-learn: Machine learning (CPU version)
- matplotlib: Visualization
- seaborn: Enhanced visualization
- cupy-cuda11x: GPU arrays (optional)
- cuml: GPU ML algorithms (optional)
- rapids-singlenode: GPU ML suite (optional)

## Step 2: Download Dataset

1. Go to: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
2. Download `US_Accidents_March23.csv` (or similar filename)
3. Place it in the `python/` directory

## Step 3: Run the Program

### Option A: Using Launcher (Recommended)
```bash
python launcher.py
```
Then choose:
- Option 1: CPU Version
- Option 2: GPU Version (if you have NVIDIA GPU)

### Option B: Direct CPU Version
```bash
python us_accidents_cpu.py
```

### Option C: Direct GPU Version
```bash
python us_accidents_gpu.py
```

## Menu Options

Once the program starts, you'll see:

```
MAIN MENU:
  1. Load Data
  
  CLASSIFICATION MODELS:
    2. Decision Tree Classifier
    3. Logistic Regression
    4. Support Vector Machine (SVM)
    5. Naive Bayes
    6. Linear Discriminant Analysis (LDA)
    7. K-Nearest Neighbors (KNN)
    8. Ensemble Fusion (Voting Classifier)
  
  REGRESSION MODELS:
    9. Decision Tree Regressor
    10. Linear Regression
    11. Random Forest Regressor
    12. K-Nearest Neighbors (KNN)
  
  UTILITIES:
    13. Run All Models
    14. Show Results Summary
    15. Generate Visualizations
    16. Exit
```

## Typical Workflow

1. **Start**: `python launcher.py`
2. **Choose**: CPU or GPU version
3. **Load Data**: Press `1`
4. **Run Models**: 
   - Option A: Run all models with `13`
   - Option B: Run individual models (2-12)
5. **View Results**: Press `14`
6. **Visualize**: Press `15`
7. **Exit**: Press `16`

## Output Files

After running models, you'll get:
- **Console output** with detailed metrics
- **us_accidents_analysis_cpu.png** (CPU version)
- **us_accidents_analysis_gpu.png** (GPU version)

Charts include:
- Classification models comparison
- Regression models comparison
- Training time comparison
- KNN optimal K visualization

## Model Descriptions

### Classification Models

**Decision Tree Classifier**
- Fast, interpretable
- Good for non-linear patterns
- Metrics: Accuracy, Precision, Recall, F1

**Logistic Regression**
- Fast, linear classification
- Good baseline model
- Provides probability estimates

**Support Vector Machine (SVM)**
- Handles non-linear patterns
- Slower training but often accurate
- Uses RBF kernel

**Naive Bayes**
- Very fast training
- Probabilistic approach
- Good for baseline comparison

**Linear Discriminant Analysis (LDA)**
- Dimensionality reduction + classification
- Assumes Gaussian distribution
- Good for multi-class problems

**K-Nearest Neighbors (KNN)**
- Instance-based learning
- Automatically finds optimal K (3-50)
- Sensitive to feature scaling

**Ensemble Fusion**
- Combines LR, NB, LDA
- Uses soft voting
- Often more robust

### Regression Models

**Decision Tree Regressor**
- Non-linear regression
- Interpretable results

**Linear Regression**
- Simple linear model
- Fast training

**Random Forest Regressor**
- Ensemble of trees
- Better generalization

**K-Nearest Neighbors (KNN)**
- Instance-based regression
- Automatically finds optimal K

## Performance Tips

1. **CPU Version**: Works on any system, slower for large datasets
2. **GPU Version**: 10-100x faster with NVIDIA GPU
3. **Data**: 5.4M samples, automatically split 80-20
4. **Features**: Automatically scaled for fair comparison
5. **K Selection**: Automatically tested K=3 to 50 for KNN

## Troubleshooting

### "Dataset not found"
- Download US_Accidents_March23.csv from Kaggle
- Place it in the same directory as the scripts

### "GPU libraries not available"
- Use CPU version instead
- Or install CUDA and cuML for GPU support

### "Memory error"
- Use CPU version (more memory efficient)
- Or reduce dataset size

### "Slow performance"
- Use GPU version if available
- CPU version is slower but works everywhere

## Example Session

```
$ python launcher.py

================================================================================
US ACCIDENTS ML ANALYSIS - LAUNCHER
================================================================================

Choose your preferred version:

  1. CPU Version (Recommended for most systems)
  2. GPU Version (Requires NVIDIA GPU with CUDA)
  3. Exit
--------------------------------------------------------------------------------
Enter choice (1-3): 1

[OK] Starting CPU Version...

================================================================================
US ACCIDENTS ML ANALYSIS - CPU VERSION
================================================================================
All Models with Interactive Menu

...

MAIN MENU:
  1. Load Data
  ...
  13. Run All Models
  ...
  16. Exit
--------------------------------------------------------------------------------
Enter choice (1-16): 1

================================================================================
LOADING DATA
================================================================================
[OK] Data loaded: (5400564, 7)
[OK] Train: 4320451, Test: 1080113
[OK] Features: 6

MAIN MENU:
...
Enter choice (1-16): 13

[Running all models...]

MAIN MENU:
...
Enter choice (1-16): 14

================================================================================
RESULTS SUMMARY
================================================================================

CLASSIFICATION MODELS:
...

REGRESSION MODELS:
...

Enter choice (1-16): 15

================================================================================
GENERATING VISUALIZATIONS
================================================================================
[OK] Saved: us_accidents_analysis_cpu.png

Enter choice (1-16): 16

[OK] Thank you for using US Accidents ML Analysis!
```

## Support

For issues or questions:
1. Check README.md
2. Review model descriptions above
3. Verify dataset is in correct location
4. Try CPU version if GPU version fails
