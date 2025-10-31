# Random Forest Classifier (from scratch)

This project trains and evaluates a Random Forest classifier implemented from scratch on the UCI Bank Marketing dataset.

Key features
- Random Forest implemented without scikit-learn (pure numpy/pandas)
- Modular: data loading, preprocessing, model, evaluation, utils, logging
- Conda environment file `environment.yml` to create `rfclassifier` env

Quickstart

1. Create conda environment and activate it:

```powershell
conda env create -f environment.yml
conda activate rfclassifier
```

2. Run training script (will download the dataset if not present):

```powershell
python scripts\train.py --data-dir data --n-trees 50 --max-depth 15
```

Outputs
- Training and evaluation log printed to console and saved to `logs/`.
 - Training and evaluation log printed to console and saved to `logs/`.
 - Evaluation report saved to `results/report.json` after training. The report includes:
	 - accuracy, baseline majority-class accuracy
	 - per-class precision/recall/F1 and macro averages
	 - ROC AUC and PR AUC for the positive class (if model supports probabilities)
	 - class distribution for the test set
	 - stratified k-fold cross-validation results (per-fold accuracy, per-class metrics, AUCs)

Evaluation guidance
- Compare model accuracy to the baseline majority-class accuracy to avoid misleading conclusions on imbalanced data.
- Inspect per-class metrics and the confusion matrix to understand whether the model is missing positives (recall) or producing false positives (precision).
- Use the CV results saved in `results/report.json` to estimate variance across folds.


Notes
- No scikit-learn is used. Implementation uses numpy and pandas.
- If you want to change hyperparameters, edit `scripts/train.py` or pass CLI args.
