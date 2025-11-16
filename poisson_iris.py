# poison_iris.py

import numpy as np
import pandas as pd
import mlflow
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def poison_data(X, poison_rate=0.05):
    X_poisoned = X.copy()
    n_poison = int(len(X) * poison_rate)
    poison_idx = np.random.choice(X.index, n_poison, replace=False)
    for idx in poison_idx:
        X_poisoned.loc[idx] = np.random.uniform(X.min().min(), X.max().max(), size=X.shape[1])
    return X_poisoned

def run_experiment(poison_rates=[0, 0.05, 0.10, 0.50]):
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    mlflow.set_experiment("iris_data_poisoning")

    for rate in poison_rates:
        print(f"\nRunning experiment with poison rate {int(rate*100)}%")
        X_train_poisoned = poison_data(X_train, poison_rate=rate) if rate > 0 else X_train
        with mlflow.start_run(run_name=f"poison_{int(rate*100)}pct"):
            model = RandomForestClassifier()
            model.fit(X_train_poisoned, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            print(f"Accuracy: {accuracy:.3f}, F1 Score: {f1:.3f}")
            mlflow.log_param("poison_rate", rate)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1)
            mlflow.sklearn.log_model(model, "model")

if __name__ == "__main__":
    run_experiment()
