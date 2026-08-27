# 🚢 Titanic Survival Prediction — Random Forest From Scratch
A machine learning project that predicts Titanic passenger survival using a custom Random Forest classifier implemented from scratch with NumPy.

The project covers the complete workflow from exploratory data analysis and feature engineering to model training, evaluation, and feature importance analysis.

---

## 📌 Project Overview
The goal is to predict whether a Titanic passenger survived based on available passenger information such as:

- Passenger class
- Sex
- Age
- Fare
- Number of siblings/spouses
- Number of parents/children
- Family size
- Passenger title
- Whether the passenger traveled alone
- Cabin deck

The project intentionally implements the core tree-based learning algorithm without using `sklearn.RandomForestClassifier`.

---

## 🎯 Objectives

- Explore the Titanic dataset
- Analyze missing values
- Study survival patterns through visualization
- Create meaningful features
- Build a Decision Tree from scratch
- Build a Random Forest from scratch
- Evaluate classification performance
- Analyze feature importance
- Demonstrate the underlying mechanics of Random Forest

---

## 📊 Dataset
The project uses a Titanic passenger dataset containing 1,310 rows and 14 original columns.

After removing the single row with a missing target value, 1,309 labeled samples are used for modeling.

### Target
`survived`

- `0` — Did not survive
- `1` — Survived

### Original Features

| Feature | Description |
|--------|-------------|
| `pclass` | Passenger class |
| `survived` | Survival target |
| `name` | Passenger name |
| `sex` | Passenger sex |
| `age` | Passenger age |
| `sibsp` | Number of siblings/spouses aboard |
| `parch` | Number of parents/children aboard |
| `ticket` | Ticket number |
| `fare` | Ticket fare |
| `cabin` | Cabin information |
| `embarked` | Port of embarkation |
| `boat` | Lifeboat information |
| `body` | Body identification number |
| `home.dest` | Home/destination |

---

## 🔍 Exploratory Data Analysis
The notebook includes visual analysis of:

- Survival distribution
- Missing values
- Survival rate by sex
- Survival rate by passenger class
- Age distribution
- Age distribution by survival
- Fare distribution by survival
- Confusion matrix
- Feature importance

The analysis shows strong relationships between survival and passenger characteristics such as sex, passenger class, fare, and age.

---

## 🛠️ Feature Engineering
Several additional features are created to improve the representation of passenger information.

### Family Size

```text
FamilySize = SibSp + Parch + 1
```

Represents the total number of people in the passenger's immediate traveling family.

### Is Alone

```text
IsAlone = 1  → passenger traveled alone
IsAlone = 0  → passenger traveled with family
```

### Fare Per Person

```text
FarePerPerson = Fare / FamilySize
```

Provides an approximate fare contribution per family member.

### Title
The passenger's title is extracted from the `Name` field and grouped into:

- `Mr`
- `Mrs`
- `Miss`
- `Master`
- `Other`

### Cabin Deck
The first character of the cabin identifier is extracted as a deck-related feature.

---

## ⚙️ Preprocessing
The preprocessing pipeline includes:

### Numerical Features
Missing numerical values are filled using the median calculated from the training set.

### Categorical Features
Categorical variables are filled using the training-set mode and converted to numerical representations using one-hot encoding.

### Data Leakage Prevention
The train/test split is performed before calculating imputation statistics.

This prevents information from the test set from influencing the preprocessing stage.

The columns `boat` and `body` are excluded from the final model because they contain information that would not be reliably available before the survival outcome.

---

## ✂️ Train / Test Split
The labeled dataset is divided into:

```text
80% → Training
20% → Testing
```

A fixed random seed is used to make the split reproducible.

```python
random_state = 42
```

---

# 🌳 Decision Tree From Scratch
The project implements a Decision Tree without using a machine learning framework's tree classifier.

The tree recursively searches for the best split using Gini impurity.

### Gini Impurity
The implementation uses:

```text
Gini = 1 - Σ(p_i²)
```

where `p_i` is the proportion of a class within the current node.

A split is selected when it produces a reduction in impurity.

---

# 🌲 Random Forest From Scratch
The Random Forest is built from multiple custom Decision Trees.

Each tree uses:

### 1. Bootstrap Sampling
Training samples are randomly sampled with replacement.

### 2. Random Feature Selection
A random subset of features is considered when searching for splits.

### 3. Independent Decision Trees
Each tree is trained on its own bootstrap sample.

### 4. Majority Voting
For classification, all trees make a prediction and the final result is determined by majority vote.

Conceptually:

```text
                Training Data
                      │
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
    Bootstrap 1   Bootstrap 2   Bootstrap N
        │             │             │
        ↓             ↓             ↓
      Tree 1        Tree 2       Tree N
        │             │             │
        └─────────────┼─────────────┘
                      ↓
              Majority Voting
                      ↓
                 Final Class
```

---

## 🔧 Random Forest Configuration
The current implementation uses:

```python
n_estimators       = 30
max_depth          = 6
min_samples_split  = 5
min_samples_leaf   = 2
max_features       = "sqrt"
random_state       = 42
```

These parameters are chosen to balance model complexity and training time for the custom implementation.

---

## 📈 Model Evaluation
The model is evaluated using the held-out test set.

The notebook calculates:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Accuracy
Measures the proportion of correctly classified passengers.

### Precision
Measures how many passengers predicted as survivors actually survived.

### Recall
Measures how many actual survivors were correctly identified.

### F1 Score
Provides a balance between precision and recall.

---

## 🧩 Confusion Matrix
The confusion matrix provides a detailed view of model predictions:

```text
                     Predicted
                  0            1

Actual 0       True Negative   False Positive

Actual 1       False Negative  True Positive
```

This makes it easier to understand which types of classification errors the model makes.

---

## 🏆 Feature Importance
The project uses permutation feature importance to estimate how strongly each feature contributes to prediction performance.

The method works by:

1. Measuring baseline test accuracy
2. Randomly shuffling one feature
3. Measuring accuracy again
4. Calculating the resulting accuracy drop

A larger accuracy drop indicates that the feature contains more predictive information for the trained model.

---

## 📊 Result Visualizations

### Feature Importance

![Feature Importance](outputs/plots/feature_importance.png)

### Class Distribution

![Class Distribution](outputs/plots/class_distribution.png)

### Prediction Distribution

![Prediction Distribution](outputs/plots/prediction_distribution.png)

### Confusion Matrix

![Confusion Matrix](outputs/plots/confusion_matrix.png)

---

## 📁 Project Structure

```text
RandomForest/
├── data/
│   └── titanic.csv
├── outputs/
│   ├── titanic_train_processed.csv
│   ├── titanic_test_processed.csv
│   └── plots/
│       ├── class_distribution.png
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       └── prediction_distribution.png
├── src/
│   ├── __init__.py
│   ├── pipeline.py
│   ├── io/
│   │   ├── __init__.py
│   │   └── csv_io.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── decision_tree.py
│   │   └── random_forest.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── preprocessor.py
│   └── visualization/
│       ├── __init__.py
│       └── plots.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── venv/
```

---

## 💻 Technologies

- Python
- NumPy
- Matplotlib

The machine learning algorithm itself is implemented from scratch rather than using `sklearn.ensemble.RandomForestClassifier`.

---

## 🚀 Running the Project
Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/titanic-random-forest-from-scratch.git
cd titanic-random-forest-from-scratch
```

Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python main.py
```

---

## 📓 Kaggle Notebook
The project is also developed and demonstrated in a Kaggle Notebook with:

- Exploratory data analysis
- Data preprocessing
- Feature engineering
- Random Forest training
- Model evaluation
- Confusion matrix
- Permutation feature importance

---

## 🧠 What This Project Demonstrates
This project focuses on understanding how Random Forest works internally, rather than treating the algorithm as a black box.

The implementation demonstrates:

- Gini impurity
- Recursive decision-tree construction
- Best split selection
- Bootstrap sampling
- Random feature selection
- Ensemble learning
- Majority voting
- Model evaluation
- Permutation-based feature importance

---

## ⚠️ Limitations
This implementation is primarily educational and is designed to demonstrate the internal mechanics of Random Forest.

It is not intended to replace optimized production implementations such as those provided by established machine learning libraries.

The current feature engineering and preprocessing pipeline is specifically designed for the Titanic dataset.

---

## 📌 Key Takeaways
The project demonstrates that a complete tabular machine learning workflow can be constructed from basic numerical operations and custom algorithmic implementations.

The main emphasis is not only on obtaining a prediction, but on understanding why a Random Forest works and how its individual components interact.

---

## 👨‍💻 Author
Developed as a machine learning project focused on implementing Decision Trees and Random Forest from scratch with NumPy.
