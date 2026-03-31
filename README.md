# 🩺 Diabetes Prediction Using Support Vector Machine (SVM)

A machine learning project that applies Support Vector Machine (SVM) to predict diabetes based on clinical health indicators. Built as part of a Data Mining course at Ho Chi Minh University of Banking.

---

## 📌 Project Overview

This project aims to build a binary classification model to predict whether a patient has diabetes (`1`) or not (`0`), using the **Pima Indians Diabetes Dataset**. The focus is on maximizing **Recall** to minimize missed diagnoses — a critical requirement in medical applications.

---

## 📂 Dataset

| Feature | Description |
|--------|-------------|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-Hour serum insulin (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes hereditary function |
| `Age` | Age (years) |
| `Outcome` | Target variable (0: No diabetes, 1: Diabetes) |

- **Total records:** 768
- **Target distribution:** Imbalanced (majority = No diabetes)

---

## 🔍 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Descriptive statistics and data shape inspection
- Distribution plots (histogram + boxplot) for all features
- Correlation heatmap to identify relationships with target variable
- Class distribution analysis of `Outcome`

### 2. Data Preprocessing
- Detection and handling of hidden missing values (zero values in clinical columns)
- Outlier treatment
- Feature scaling using `StandardScaler`

### 3. Model Building
- Baseline model: **Linear SVM**
- Improved model: **RBF Kernel SVM** with class balancing (`class_weight='balanced'`)
- Hyperparameter tuning with **GridSearchCV** (scoring: F1)
- Decision threshold adjustment experiments

### 4. Model Evaluation
| Metric | Baseline (Linear SVM) | Optimized (RBF + Balanced) |
|--------|----------------------|---------------------------|
| Accuracy | 71% | Higher |
| Recall (Class 1) | 46% | **76%** |
| Precision (Class 1) | 61% | 63% |
| False Negatives | 29 | **13** |

Evaluation tools: Confusion Matrix, Classification Report, ROC-AUC Curve

---

## 🛠️ Technologies Used

- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- **Environment:** Google Colab
- **Models:** SVM (Linear & RBF), Logistic Regression (comparison)

---

## 💡 Key Findings

- Class imbalance caused the baseline model to be biased toward the majority class, resulting in high False Negatives
- Applying `class_weight='balanced'` with RBF kernel significantly boosted Recall from **46% → 76%**
- Decision threshold tuning could not push Precision above 0.70 without sacrificing Recall
- The balanced class model was selected as the final model for its best overall performance

---

## 👩‍💻 Author

**Nguyen Thi My Vien**  
Management Information Systems — Ho Chi Minh University of Banking  
📧 nguyenvien.work@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/nguyenthimyvien/) | [GitHub](https://github.com/myxxzin)