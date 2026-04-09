# Challenge 2: Semi-Supervised Learning

## Project Description

This project implements advanced **Semi-Supervised Learning** techniques to address classification problems with limitedly labeled datasets. The objective is to develop models that leverage both labeled and unlabeled data to improve predictive accuracy.

Supervised baselines (Logistic Regression and Random Forest) are compared against a Self-Training semi-supervised method, with emphasis on statistical rigor (multiple random seeds), error analysis, and failure modes in pseudo-labeling.

## Group 4 Members

- Yader Quiroga
- Rosa Lopez
- Diego Garzon

**Course:** Machine Learning - Challenge 2: Learning with Limited Labels
**Institution:** Universidad Distrital Francisco José de Caldas

---

## Prerequisites

Before you start, make sure you meet the following requirements:

- **Python 3.9 or higher** (version 3.10 or 3.11 recommended)
- **pip** included with Python
- **Git** (optional, for version control)
- **Internet access** (to download datasets from UCI Machine Learning Repository)

### Verify Python Installation

Open PowerShell or Command Prompt and run:

```powershell
python --version
```

If you see Python 3.9+, you are ready to continue.

---

## Installation and Configuration

### 1. Download or Clone the Repository

```powershell
cd %UserProfile%\[project path]
cd challenge2__4
```

Or if you have the project as a ZIP file, extract all files to a folder of your choice.

### 2. Create a Virtual Environment (Recommended)

It is highly recommended to use a virtual environment to isolate project dependencies.

**Step 1: Create the environment**

```powershell
python -m venv venv
```

**Step 2: Activate the environment**

```powershell
.\venv\Scripts\activate
```

You will see the prompt change to something like:

```
(venv) C:\Users\yourname\challenge2__4>
```

If you cannot execute scripts in PowerShell, first run this command:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 3. Install Dependencies

Once the virtual environment is activated, install all dependencies:

```powershell
pip install .
```

This command reads the `pyproject.toml` file and automatically installs:

- **numpy**: Numerical computations
- **pandas**: Data manipulation
- **scikit-learn**: Machine Learning algorithms
- **matplotlib**: Data visualization
- **seaborn**: Advanced statistical visualization
- **jupyterlab**: Interactive Jupyter environment
- **python-dotenv**: Environment variable management
- **ucimlrepo**: UCI dataset downloads

**Estimated time:** 2-5 minutes

To verify everything was installed correctly:

```powershell
pip list
```

### 4. Development Mode Installation (Optional)

If you want to contribute or make changes to the code:

```powershell
pip install -e ".[dev]"
```

This installs additional dependencies like pytest, black (formatter), flake8 (linter), and mypy (type checker).

---

## Project Structure

```
challenge2__4/
├── data/
│   ├── heart_disease_labeled.csv        (Labeled data - 10%)
│   ├── heart_disease_unlabeled.csv      (Unlabeled data - 70%)
│   └── heart_disease_test.csv           (Test data - 20%)
│
├── models/
│   ├── .keep
│   └── [trained models will be saved here]
│
├── logs/
│   ├── data_loading.log                 (Data loading log)
│   ├── training.log                     (Training log)
│   ├── results.json                     (Metrics results)
│   ├── metrics_comparison.png
│   ├── metrics_grouped_comparison.png
│   └── failure_modes_analysis.png
│
├── notebooks/
│   └── best_run.ipynb                   (Main notebook with analysis)
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py                   (Download and preprocess data)
│   └── train_ssl.py                     (Train baseline and SSL models)
│
├── pyproject.toml                       (PEP 621 configuration)
├── .gitignore
└── README.md                            (This file)
```

### Directory Descriptions

| Directory | Description |
|-----------|------------|
| `data/` | Stores datasets in CSV format. Downloaded and preprocessed files are stored here. |
| `models/` | Trained models (when save implementation is added). Ignored by Git except `.keep`. |
| `logs/` | Execution logs, result metrics, and generated graphs. |
| `notebooks/` | Jupyter Notebooks for interactive analysis and results visualization. |
| `src/` | Python source code: data modules, training, and utilities. |

---

## Usage Guide - Complete Workflow

This project must be executed in the following order:

### Step 1: Download and Prepare Data

This command downloads the "Heart Disease" dataset from UCI ML Repository, cleans it, encodes categorical variables, and splits it into:
- 10% labeled data
- 70% unlabeled data
- 20% test data

**Command:**

```powershell
python src/data_loader.py
```

**Expected output:**
- `data/heart_disease_labeled.csv`
- `data/heart_disease_unlabeled.csv`
- `data/heart_disease_test.csv`
- `logs/data_loading.log`

**Estimated duration:** 1-2 minutes

### Step 2: Train Models (Baseline and SSL)

This command trains:
1. **Logistic Regression** (supervised baseline with 10% data)
2. **Random Forest** (supervised baseline with 10% data)
3. **Self-Training SSL** (semi-supervised method)

Each model is trained with 3 different seeds (42, 123, 456) for statistical rigor.

**Command:**

```powershell
python src/train_ssl.py
```

**Expected output:**
- `logs/results.json` - Metrics: Accuracy, F1-Score, AUC (mean ± std)
- `logs/training.log` - Detailed training record

**Estimated duration:** 3-5 minutes

### Step 3: Analyze Results with Jupyter

Open the interactive notebook containing:
- Dataset summary
- Comparative results table
- Graphs with error bars
- Analysis of pseudo-labeling failure modes

**Command:**

```powershell
jupyter lab notebooks/best_run.ipynb
```

A browser window will open. Run all cells (Kernel > Restart Kernel and Run All Cells or Ctrl+Shift+Enter in each cell).

**Estimated duration:** 2-3 minutes to run all cells

---

## Complete End-to-End Workflow

To run the project from start to finish:

```powershell
# 1. Activate virtual environment (if not already active)
.\venv\Scripts\activate

# 2. Download and prepare data
python src/data_loader.py

# 3. Train models
python src/train_ssl.py

# 4. Open Jupyter for analysis
jupyter lab notebooks/best_run.ipynb
```

---

## Results Interpretation

### results.json File

Contains statistics in the format:

```json
{
  "statistics": {
    "baseline_lr": {
      "accuracy": {"mean": 0.7234, "std": 0.0145},
      "f1_score": {"mean": 0.7156, "std": 0.0168},
      "auc": {"mean": 0.8123, "std": 0.0234}
    },
    "baseline_rf": {...},
    "ssl_self_training": {...}
  }
}
```

- **mean**: Average metric across 3 seeds
- **std**: Standard deviation (variability)
- Lower std indicates greater stability

### Generated Graphs

- `metrics_comparison.png`: Three graphs (one per metric)
- `metrics_grouped_comparison.png`: Grouped comparison of all models
- `failure_modes_analysis.png`: Analysis of low-confidence predictions

---

## Troubleshooting

### Error: "ModuleNotFoundError: No module named 'pandas'"

Solution: Make sure the virtual environment is activated:

```powershell
.\venv\Scripts\activate
```

Then reinstall:

```powershell
pip install .
```

### Error: "urllib.error.URLError" when downloading dataset

Solution: Verify your internet connection. The script requires access to UCI ML Repository (https://archive.ics.uci.edu/).

### Error: "jupyter: The term 'jupyter' is not recognized"

Solution: Install jupyterlab explicitly:

```powershell
pip install jupyterlab
```

### Error: Permission denied on .venv\Scripts\activate

Solution: Change PowerShell execution policy:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Respond with `Y` when confirmation is requested.

---

## Expected Outputs and Metrics

For the "Heart Disease" dataset (binary classification):

| Model | Accuracy | F1-Score | AUC |
|--------|----------|----------|-----|
| Logistic Regression | ~0.72-0.74 | ~0.71-0.73 | ~0.81-0.83 |
| Random Forest | ~0.73-0.75 | ~0.72-0.74 | ~0.82-0.84 |
| Self-Training SSL | ~0.74-0.76 | ~0.73-0.75 | ~0.83-0.85 |

Actual values will vary depending on the dataset and random seeds.

---

## Advanced Configuration

### Change the Dataset

Edit `src/train_ssl.py` line 421:

```python
loader = DataLoader(dataset_name='adult', random_state=42)  # Change to 'adult'
```

Available datasets in UCI:
- `heart_disease` (default)
- `adult`

### Adjust SSL Confidence Threshold

Edit `src/train_ssl.py` line 293:

```python
st_model = SelfTrainingClassifier(
    base_estimator=base_estimator,
    confidence_threshold=0.85,  # Change from 0.9 to another value
    max_iterations=10
)
```

- Higher values (0.95): More conservative, less pseudo-labeled data
- Lower values (0.7): More aggressive, higher risk of errors

### Change Random Seeds

Edit `src/train_ssl.py` line 420:

```python
trainer = SSLTrainer(
    ...
    random_seeds=[42, 123, 456, 789, 999]  # Add more seeds
)
```

---

## Reproducibility

All stochastic operations use fixed seeds:
- Data splitting: `random_state=42`
- Baselines LR/RF: `random_state in [42, 123, 456]`
- Self-Training: `random_state in [42, 123, 456]`
- Train-test splits: `stratify=True`

Result: The same commands always generate the same results.

---

## Logging and Auditing

- [OK] data_loading.py generates: `logs/data_loading.log`
  - Details: download, cleaning, encoding, splitting

- [OK] train_ssl.py generates: `logs/training.log`
  - Details: training per seed, metrics, iterations

- [OK] Results saved: `logs/results.json`
  - Calculates: mean ± std for Accuracy, F1-Score, AUC

---

## Important Notes

1. **Test Set Privacy**: Test data is NEVER used during SSL, maintaining strict validation.

2. **Pseudo-Labeling**: System only labels samples with probability >= 0.9.

3. **Class Handling**: Stratification is used to maintain class distributions.

4. **Logging**: All processes are recorded in `logs/`. Useful for debugging.

5. **Git**: CSV files and models are automatically ignored. Only scripts and notebooks are versioned.

---

## Credits and Attribution

**Group 4:**
- Yader Quiroga
- Rosa Lopez
- Diego Garzon

**Course:** Challenge 2 - Machine Learning (Semi-Supervised Learning)
**Institution:** Universidad Distrital Francisco José de Caldas
**Professor:** Carlos Andrés Sierra, M.Sc.

**Main Libraries:**
- scikit-learn (Baselines and SSL)
- pandas (Data manipulation)
- ucimlrepo (Dataset downloads)

---

**Last updated:** April 2026
**Project version:** 0.1.0
