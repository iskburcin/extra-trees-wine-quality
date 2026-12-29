# Extra Trees – Wine Quality Classification

A machine learning team project for the **Introduction to Machine Learning** course at **Düzce University, Computer Engineering** (Fall 2026).

🌐 **Project website:** https://iskburcin.github.io/extra-trees-wine-quality/
 · [▶ Web slides](https://iskburcin.github.io/extra-trees-wine-quality/slides.html) (arrow keys, `F` for full screen)
 · [📓 Notebook preview](https://iskburcin.github.io/extra-trees-wine-quality/notebook.html)

Our team was given **Extra Trees (Extremely Randomized Trees)**, model #9 on the course list. The project has two goals:

1. **Teach the model:** explain what Extra Trees is, how it chooses its splits at random, and how its hyperparameters change its behaviour.
2. **Apply the model to a real problem:** predict whether a wine is *good* (quality ≥ 7) using only 11 laboratory measurements and the wine type.

## Team

| Member | Part in the presentation |
|---|---|
| **Pelin Güler Yılmaz** | Introduction: decision trees, ensembles, why randomness helps |
| **Burçin Işık** | The algorithm, a worked example by hand, hyperparameters |
| **Yağmur Yılmaz** | Strengths and weaknesses, applications, demo, project results |

## About the model

Extra Trees (Geurts, Ernst & Wehenkel, 2006) is an ensemble of decision trees. It differs from Random Forest in two ways:

- each tree is trained on the **whole** training set, with no bootstrap sample by default;
- at each node, **one random cut point** is drawn for each of K randomly chosen features, and the best of these K candidates is used. There is no search for the optimal threshold.

This makes the trees more diverse (lower variance) and training faster, usually with the same accuracy as Random Forest.

## Dataset

**Wine Quality** (Cortez et al., 2009) from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality), license CC BY 4.0. It has red and white *Vinho Verde* wines: 6,497 rows, 11 physico-chemical features, plus the wine type and a quality score from 0 to 10.

- `data/winequality-red.csv`, `data/winequality-white.csv`: the original files
- `data/wine_quality_combined.csv`: both files joined, with a `type` column (this is the file the notebook uses)

## What the notebook does

`ExtraTrees_WineQuality.ipynb` follows eight steps:

1. **Explore the data:** columns, size, target balance (only about 19 % of the wines are good).
2. **Clean the data:** check for missing values, remove 1,177 duplicates, check outliers, one-hot encode `type`.
3. **Create and select features:** 4 new chemistry-based features, then `SelectFromModel`.
4. **Fair setup:** stratified 80/20 split, 5-fold stratified CV, everything inside one `Pipeline`, so nothing leaks from the test data.
5. **Baselines:** `DummyClassifier` and Logistic Regression.
6. **Tuning:** `GridSearchCV` over 216 settings (`n_estimators`, `max_features`, `min_samples_leaf`, `class_weight`, selection threshold), plus a comparison with Random Forest.
7. **Evaluation on the test set, once:** accuracy, precision, recall, F1, confusion matrix, ROC-AUC.
8. **Error analysis:** where the model is wrong, and permutation importance.

### Results on the test set

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (most frequent) | 0.810 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.727 | 0.391 | 0.782 | 0.521 | 0.815 |
| **Extra Trees (tuned)** | **0.801** | **0.483** | 0.713 | **0.576** | **0.860** |

Random Forest reached almost the same CV score (F1 0.562 vs. 0.566), but Extra Trees trained about 2× faster. Most mistakes are wines with quality 6 or 7, right at the class border.

## Repository structure

```
├── ExtraTrees_WineQuality.ipynb   # main project notebook (all outputs included)
├── demo/demo.ipynb                # 3-minute classroom demo on scikit-learn's wine data
├── data/                          # dataset (original + combined CSV)
├── docs/                          # GitHub Pages site (landing page, web slides, notebook HTML)
├── figs/                          # figures saved by the notebook
├── requirements.txt
└── README.md
```

## Setup

You need Python 3.10 or newer (we used 3.12).

```bash
# 1. clone the repository
git clone https://github.com/iskburcin/extra-trees-wine-quality.git
cd extra-trees-wine-quality

# 2. create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. install the packages
pip install -r requirements.txt

# 4. start Jupyter and open ExtraTrees_WineQuality.ipynb
jupyter notebook
```

Run all cells from top to bottom (**Kernel → Restart & Run All**). The full grid search takes about 10–15 minutes on a normal laptop. You can also run the notebook without opening it:

```bash
jupyter nbconvert --to notebook --execute --inplace ExtraTrees_WineQuality.ipynb
```

**Google Colab:** upload the notebook and the `data/` folder (keep the folder name), then run all cells. All packages are already installed on Colab.

All random steps use `random_state=42`, so the scores are reproducible. Timing results depend on the machine.

## References

- Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
- Uğuz, S. (2021). *Makine Öğrenmesi: Teorik Yönleri ve Python Uygulaması* (2nd ed.). Nobel Yayınları.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4), 547–553.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
