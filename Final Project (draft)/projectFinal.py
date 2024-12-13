import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Define paths to datasets
dataset_paths = {
    "dropout": "Users/anthonyvillalino/Desktop/COGS 118A Final Project/Data Sets/dropout/data.csv",
    "breast_cancer": "Users/anthonyvillalino/Desktop/COGS 118A Final Project/Data Sets/breast cancer/dataR2.csv",
    "tic_tac_toe": "Users/anthonyvillalino/Desktop/COGS 118A Final Project/Data Sets/endgame/tic-tac-toe.data",
    "urban_land_train": "Users/anthonyvillalino/Desktop/COGS 118A Final Project/Data Sets/urban land/training.csv",
    "urban_land_test": "Users/anthonyvillalino/Desktop/COGS 118A Final Project/Data Sets/urban land/testing.csv",
}

# Helper functions
def preprocess_data(file_path, target_column, categorical=False):
    """Loads and preprocesses the dataset."""
    data = pd.read_csv(file_path)
    if categorical:
        data = pd.get_dummies(data)
    else:
        le = LabelEncoder()
        data[target_column] = le.fit_transform(data[target_column])
    X = data.drop(columns=target_column)
    y = data[target_column]
    return X, y

def evaluate_model(X, y, model, metric, cv=5):
    """Performs cross-validation and evaluates a model using the specified metric."""
    scores = []
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        if metric == 'ROC':
            score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        elif metric == 'FSC':
            score = f1_score(y_test, y_pred)
        elif metric == 'APR':
            score = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])
        scores.append(score)
    return np.mean(scores), np.std(scores)

# Prepare classifiers
classifiers = {
    "SVM": SVC(kernel='rbf', probability=True),
    "Random Forest": RandomForestClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Neural Network": MLPClassifier(max_iter=1000),
    "Logistic Regression": LogisticRegression()
}

metrics = {
    "SVM": "ROC",
    "Random Forest": "ROC",
    "Decision Tree": "FSC",
    "Neural Network": "APR",
    "Logistic Regression": "ROC"
}

# Dataset preparation
datasets = {
    "dropout": preprocess_data(dataset_paths["dropout"], target_column="Target", categorical=True),
    "breast_cancer": preprocess_data(dataset_paths["breast_cancer"], target_column="Classification"),
    "tic_tac_toe": preprocess_data(dataset_paths["tic_tac_toe"], target_column="Class"),
    "urban_land_train": preprocess_data(dataset_paths["urban_land_train"], target_column="class"),
}

# Evaluate classifiers on datasets
results = {}
for clf_name, clf in classifiers.items():
    results[clf_name] = {}
    for dataset_name, (X, y) in datasets.items():
        mean_score, std_score = evaluate_model(X, y, clf, metrics[clf_name])
        results[clf_name][dataset_name] = {"mean": mean_score, "std": std_score}

# Display results
for clf_name, clf_results in results.items():
    print(f"Classifier: {clf_name}")
    for dataset_name, scores in clf_results.items():
        print(f"  Dataset: {dataset_name}, Mean {metrics[clf_name]}: {scores['mean']:.3f}, Std: {scores['std']:.3f}")
