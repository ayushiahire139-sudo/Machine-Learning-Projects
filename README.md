# 🤖 Machine Learning Projects

End-to-end **Machine Learning** implementations covering regression, classification, clustering, preprocessing pipelines, experiment tracking (MLflow), and model evaluation using **Python, NumPy, Pandas, and Scikit-learn**.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-7C3AED?style=for-the-badge)

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Learning Objectives](#-learning-objectives)
- [Technologies Used](#-technologies-used)
- [Folder Structure](#-folder-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Instructions](#-usage-instructions)
- [Future Improvements](#-future-improvements)
- [License](#-license)
- [Author](#-author)

---

## 📌 Overview

This repository organizes core classical Machine Learning workflows into clean, reproducible modules—using leak-free `Pipeline` objects, cross-validation, hyperparameter tuning, and standard evaluation metrics. It also includes my existing **End-to-End MLflow Iris Pipeline** notebook (`04_End_to_End_Pipelines/`).

---

## 🎯 Learning Objectives

- Implement and compare **Regression** models (Linear, Ridge, Lasso) using MAE, RMSE, and R².
- Train and benchmark **Classification** algorithms (Logistic Regression, Decision Tree, Random Forest, SVM).
- Perform **Unsupervised Clustering** with K-Means, Elbow Inertia analysis, and Silhouette scoring.
- Build leak-free `Scikit-learn` pipelines with `ColumnTransformer`, scaling, encoding, and `GridSearchCV`.
- Evaluate models rigorously with `StratifiedKFold`, confusion matrices, Precision, Recall, F1, and ROC-AUC.

---

## 🛠️ Technologies Used

- **Language:** Python 3.10+
- **Libraries:** NumPy, Pandas, Scikit-learn, Matplotlib, Joblib
- **Notebook / Tracking:** Jupyter Notebook, MLflow (in `Pr6_End_to_End_ML_Pipeline.ipynb`)

---

## 📂 Folder Structure

```text
Machine-Learning-Projects/
├── 01_Regression/
│   └── linear_and_ridge_regression.py
├── 02_Classification/
│   └── classification_comparison.py
├── 03_Clustering/
│   └── kmeans_and_silhouette.py
├── 04_End_to_End_Pipelines/
│   ├── Pr6_End_to_End_ML_Pipeline.ipynb   # Existing MLflow + Iris pipeline notebook
│   └── sklearn_pipeline_template.py
├── 05_Model_Evaluation/
│   └── evaluation_metrics_cv.py
├── datasets/
│   └── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation & Setup

```bash
git clone https://github.com/ayushiahire139-sudo/Machine-Learning-Projects.git
cd Machine-Learning-Projects

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## ▶️ Usage Instructions

Run any script directly (all scripts use built-in Scikit-learn datasets):

```bash
python 01_Regression/linear_and_ridge_regression.py
python 02_Classification/classification_comparison.py
python 03_Clustering/kmeans_and_silhouette.py
python 04_End_to_End_Pipelines/sklearn_pipeline_template.py
python 05_Model_Evaluation/evaluation_metrics_cv.py
```

For the MLflow notebook (`Pr6_End_to_End_ML_Pipeline.ipynb`), install `mlflow` and open in Jupyter / VS Code:

```bash
pip install mlflow jupyter
jupyter notebook 04_End_to_End_Pipelines/Pr6_End_to_End_ML_Pipeline.ipynb
```

---

## 🚀 Future Improvements

- Add SHAP / permutation feature importance explainability scripts.
- Add Gradient Boosting (`XGBoost` / `LightGBM`) benchmark comparisons.
- Add saved sample evaluation plots in a `screenshots/` folder.
- Add unit tests for preprocessing pipelines.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👩‍💻 Author

**Ayushi Ahire**  
Third-Year Artificial Intelligence & Data Science Student  
Sanjivani University, College of Engineering & Technology  
[GitHub](https://github.com/ayushiahire139-sudo) • [LinkedIn](https://www.linkedin.com/in/ayushi-ahire-462686319/)
