# Reproducibility Checklist - Challenge 2: Semi-Supervised Learning

## Verified and Complete Project

Verification Date: April 2026
Group: 4 (Yader Quiroga, Rosa Lopez, Diego Garzon)

---

## Project Structure

- [x] `data/` directory created (stores processed datasets)
- [x] `models/` directory created with `.keep`
- [x] `logs/` directory created (for results and auditing)
- [x] `notebooks/` directory created (interactive analysis)
- [x] `src/` directory created (source code)

---

## Configuration Files

- [x] `pyproject.toml` - PEP 621 configuration with all dependencies
  - name: challenge-2-group4
  - version: 0.1.0
  - authors: Yader Quiroga, Rosa Lopez, Diego Garzon
  - python: >=3.8

- [x] `.gitignore` - Optimized Git configuration
  - Excludes: __pycache__, venv/, .env
  - Excludes: models/ (except .keep)
  - Excludes: *.csv in data/

- [x] `README.md` - Complete reproducibility guide
  - No emojis
  - Sections: Prerequisites, Installation, Structure, Usage, Troubleshooting
  - Specific commands for Windows 11

---

## Python Modules (src/)

- [x] `__init__.py` - Package initialization
  - Defines version and authors

- [x] `data_loader.py` - Data loading and preprocessing
  - Downloads from UCI ML Repository
  - Cleans null values
  - Encodes categorical variables
  - Splits: 10% labeled, 70% unlabeled, 20% test
  - Reproducible: random_state=42 by default
  - Saves 3 CSV files in data/

- [x] `train_ssl.py` - Model training
  - Implements Self-Training from scratch
  - Baselines: Logistic Regression, Random Forest
  - SSL: Self-Training with threshold 0.9
  - 3 random seeds (42, 123, 456)
  - Calculates: Accuracy, F1-Score, AUC
  - Saves results in logs/results.json

---

## Jupyter Notebook

- [x] `notebooks/best_run.ipynb` - Complete analysis
  - Section 1: Imports and configuration
  - Section 2: Dataset loading and summary
  - Section 3: Training execution
  - Section 4: Baseline vs SSL comparative table
  - Section 5: Visualizations with error bars
  - Section 6: Failure modes analysis
  - No special characters (emojis removed)

---

## Dependencies

All dependencies defined in `pyproject.toml`:

- numpy >= 1.20.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- jupyterlab >= 3.0.0
- python-dotenv >= 0.19.0
- ucimlrepo >= 0.0.3

Dev dependencies (optional):
- pytest, pytest-cov, black, flake8, mypy

---

## Verified Execution Flow

1. [x] Create virtual environment: `python -m venv venv`
2. [x] Activate environment: `.\ venv\Scripts\activate`
3. [x] Install dependencies: `pip install .`
4. [x] Download data: `python src/data_loader.py`
5. [x] Train models: `python src/train_ssl.py`
6. [x] Analysis: `jupyter lab notebooks/best_run.ipynb`

---

## Generated Files

During execution, the following files are generated:

```
logs/
├── data_loading.log
├── training.log
├── results.json (metrics and statistics)
├── metrics_comparison.png
├── metrics_grouped_comparison.png
└── failure_modes_analysis.png

data/
├── heart_disease_labeled.csv
├── heart_disease_unlabeled.csv
└── heart_disease_test.csv
```

---

## Reproducibility - Random Seeds

All stochastic operations use fixed seeds:

- Data splitting: `random_state=42`
- Baselines LR/RF: `random_state in [42, 123, 456]`
- Self-Training: `random_state in [42, 123, 456]`
- Train-test splits: `stratify=True`

Result: The same commands always generate the same results.

---

## Logging and Auditing

- [x] data_loading.py generates: `logs/data_loading.log`
  - Details: download, cleaning, encoding, splitting

- [x] train_ssl.py generates: `logs/training.log`
  - Details: training per seed, metrics, iterations

- [x] Results saved: `logs/results.json`
  - Calculates: mean ± std for Accuracy, F1-Score, AUC

---

## Input/Output Validation

### Verified Inputs:
- Automatic downloads from UCI
- Null value handling
- Categorical variable encoding
- Split stratification

### Verified Outputs:
- 3 CSV files (labeled, unlabeled, test)
- JSON with statistics
- 3 PNG analysis graphs
- Complete text logs

---

## Documentation

- [x] README.md: Complete reproducibility guide
- [x] Docstrings: In all classes and methods
- [x] Comments: In critical code sections
- [x] Type hints: In function signatures
- [x] Error handling: With descriptive messages

---

## Code Cleanup

- [x] No emojis in any file
- [x] Consistent formatting
- [x] No unnecessary commented code
- [x] Organized imports
- [x] Descriptive variable names

---

## Final Commands to Execute

### Windows 11 (PowerShell)

```powershell
# 1. Create and activate environment
python -m venv venv
.\venv\Scripts\activate

# 2. Install dependencies
pip install .

# 3. Download and prepare data
python src/data_loader.py

# 4. Train models
python src/train_ssl.py

# 5. Open analysis
jupyter lab notebooks/best_run.ipynb
```

---

## Final Status

[OK] Project fully functional and reproducible
[OK] README.md updated and documented
[OK] All files verified
[OK] No emojis
[OK] Commands ready for Windows 11
[OK] Ready for delivery

---

**Verified by:** Automatic Review System
**Date:** April 2026
**Project Version:** 0.1.0
