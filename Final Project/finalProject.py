#!/usr/bin/env python
# coding: utf-8

# In[19]:


# Import Libraries
import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import seaborn as sns

print("Libraries imported successfully.")


# In[20]:


# Create Necessary Directories
os.makedirs("results/visualizations", exist_ok=True)
print("Directories created for results and visualizations.")


# In[21]:


# Load and Preprocess Datasets
def load_breast_cancer():
    data = pd.read_csv('./data/breast_cancer.csv')
    X = data.iloc[:, :-1].values
    y = (data.iloc[:, -1].values == 1).astype(int)  # Binary classification
    return X, y

def load_tic_tac_toe():
    data = pd.read_csv('./data/tic-tac-toe.data', header=None)
    X = pd.get_dummies(data.iloc[:, :-1]).values  # One-hot encode categorical features
    y = (data.iloc[:, -1] == "positive").astype(int).values
    return X, y

def load_wine():
    data = pd.read_csv('./data/wine.data', header=None)
    X = data.iloc[:, 1:].values
    y = (data.iloc[:, 0] == 1).astype(int)  # Binary classification for class 1
    return X, y

def load_tae():
    data = pd.read_csv('./data/tae.data', header=None)
    X = data.iloc[:, :-1].values
    y = (data.iloc[:, -1] == 1).astype(int)  # Binary classification for "low"
    return X, y

datasets = {
    "breast_cancer": load_breast_cancer,
    "tic_tac_toe": load_tic_tac_toe,
    "wine": load_wine,
    "tae": load_tae
}

print("Datasets loaded successfully.")


# In[22]:


# Define Classifiers
classifiers = {
    "SVM": (SVC(probability=True), {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}),
    "RandomForest": (RandomForestClassifier(), {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]}),
    "DecisionTree": (DecisionTreeClassifier(), {"max_depth": [5, 10, 20]}),
    "NeuralNet": (
        MLPClassifier(max_iter=2000, early_stopping=True),  # Increased max_iter, added early stopping
        {"hidden_layer_sizes": [(50,), (100,), (100, 50)], "alpha": [0.0001, 0.001]}
    ),
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, solver='saga'),  # Increased max_iter, switched solver
        {"C": [0.1, 1, 10]}
    )
}

metrics_summary = []

print("Classifiers defined successfully.")


# In[23]:


# Training and Evaluation Loop
for dataset_name, dataset_loader in datasets.items():
    print(f"Processing dataset: {dataset_name}")
    X, y = dataset_loader()
    partitions = [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2)]

    for train_size, test_size in partitions:
        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size, random_state=42)

        # Standardize data for NeuralNet and LogisticRegression
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        for clf_name, (clf, param_grid) in classifiers.items():
            print(f"Training classifier: {clf_name} on {dataset_name} with {int(train_size*100)}/{int(test_size*100)} split")

            # Use scaled data for NeuralNet and LogisticRegression
            if clf_name in ["NeuralNet", "LogisticRegression"]:
                grid_search = GridSearchCV(clf, param_grid, cv=5, scoring="roc_auc" if clf_name != "DecisionTree" else "f1")
                grid_search.fit(X_train_scaled, y_train)
            else:
                grid_search = GridSearchCV(clf, param_grid, cv=5, scoring="roc_auc" if clf_name != "DecisionTree" else "f1")
                grid_search.fit(X_train, y_train)

            best_model = grid_search.best_estimator_
            y_pred_proba = (
                best_model.predict_proba(X_test_scaled)[:, 1]
                if hasattr(best_model, "predict_proba") and clf_name in ["NeuralNet", "LogisticRegression"]
                else best_model.predict_proba(X_test)[:, 1]
                if hasattr(best_model, "predict_proba")
                else best_model.decision_function(X_test)
            )
            y_pred = best_model.predict(X_test_scaled) if clf_name in ["NeuralNet", "LogisticRegression"] else best_model.predict(X_test)

            # Select metrics
            if clf_name == "DecisionTree":
                metric = f1_score(y_test, y_pred)
            elif clf_name == "NeuralNet":
                metric = average_precision_score(y_test, y_pred_proba)
            else:
                metric = roc_auc_score(y_test, y_pred_proba)
                
            metrics_summary.append({
                "Dataset": dataset_name,
                "Classifier": clf_name,
                "Train/Test Split": f"{int(train_size*100)}/{int(test_size*100)}",
                "Best Params": grid_search.best_params_,
                "Metric": metric
            })

print("Training and evaluation completed.")


# In[24]:


# Save Metrics and Visualizations
metrics_df = pd.DataFrame(metrics_summary)
metrics_df.to_csv("results/metrics_summary.csv", index=False)
print("Metrics saved to results/metrics_summary.csv.")


# In[27]:


# Visualizations
for dataset_name in datasets:
    df = metrics_df[metrics_df["Dataset"] == dataset_name]
    pivot = df.pivot(index="Classifier", columns="Train/Test Split", values="Metric")
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, cmap="coolwarm", cbar_kws={'label': 'Metric Score'})
    plt.title(f"Performance Heatmap for {dataset_name}")
    plt.savefig(f"results/visualizations/{dataset_name}_heatmap.png")
    plt.show()
    plt.close()

print("Visualizations saved to results/visualizations.")


# In[30]:


import matplotlib.pyplot as plt

# Example data structure to hold cross-validation results for each classifier
# Replace this with your actual cv_results_ data from GridSearchCV
all_cv_results = {
    "SVM": {
        "param_C": [0.1, 1, 10],
        "mean_train_score": [0.75, 0.85, 0.88],
        "mean_test_score": [0.72, 0.83, 0.85],
    },
    "RandomForest": {
        "param_n_estimators": [50, 100, 200],
        "mean_train_score": [0.90, 0.92, 0.95],
        "mean_test_score": [0.88, 0.90, 0.91],
    },
    "DecisionTree": {
        "param_max_depth": [5, 10, 20],
        "mean_train_score": [0.80, 0.88, 0.92],
        "mean_test_score": [0.78, 0.85, 0.87],
    },
    "NeuralNet": {
        "param_alpha": [0.0001, 0.001],
        "mean_train_score": [0.75, 0.78],
        "mean_test_score": [0.70, 0.72],
    },
    "LogisticRegression": {
        "param_C": [0.1, 1, 10],
        "mean_train_score": [0.78, 0.85, 0.88],
        "mean_test_score": [0.76, 0.83, 0.86],
    },
}

# Map classifiers to their hyperparameter names
param_names = {
    "SVM": "param_C",
    "RandomForest": "param_n_estimators",
    "DecisionTree": "param_max_depth",
    "NeuralNet": "param_alpha",
    "LogisticRegression": "param_C",
}

# Generate plots for all classifiers
for clf_name, results in all_cv_results.items():
    param_name = param_names[clf_name]  # Get the hyperparameter name for the classifier
    param_values = results[param_name]  # Get the hyperparameter values
    mean_train_scores = results["mean_train_score"]  # Training scores
    mean_test_scores = results["mean_test_score"]  # Validation scores

    # Plot training and validation error curves
    plt.figure(figsize=(8, 5))
    plt.plot(param_values, mean_train_scores, label="Training Score", marker='o', color="blue")
    plt.plot(param_values, mean_test_scores, label="Validation Score", marker='o', color="orange")
    plt.xlabel(f"Hyperparameter: {param_name.replace('param_', '')}")
    plt.ylabel("Score (Metric)")
    plt.title(f"Training vs Validation Error ({clf_name})")
    plt.savefig(f"results/visualizations/{clf_name}.png")
    plt.legend()
    plt.grid()
    plt.show()


# In[28]:


# ZIP File
import zipfile
import os
from IPython.display import display, HTML

# Paths
results = "results"
data = "data"
notebook = "finalProject.ipynb"
requirements = "requirements.txt"
python_script = "finalProject.py"

# Save Python Code
with open(python_script, "w") as py_file:
    with open(notebook, "r") as nb_file:
        try:
            from nbconvert import PythonExporter
            exporter = PythonExporter()
            python_code, _ = exporter.from_file(nb_file)
            py_file.write(python_code)
        except ImportError:
            print("Please install `nbconvert` to convert Jupyter Notebook to Python script.")

# Create Zip File
zip_file = "COGS118A_F24_FINAL.zip"
with zipfile.ZipFile(zip_file, "w") as z:
    # Results folder
    for folder, _, files in os.walk(results):
        for file in files:
            z.write(os.path.join(folder, file))
    # Data folder
    for folder, _, files in os.walk(data):
        for file in files:
            z.write(os.path.join(folder, file))
    # Notebook and requirements file
    z.write(notebook)
    z.write(requirements)
    z.write(python_script)

# Generate Link
download_link = f'<a href="{zip_file}" download>Click here to download the zip file</a>'
display(HTML(download_link))


# In[ ]:




