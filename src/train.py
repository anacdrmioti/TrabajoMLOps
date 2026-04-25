import os
import pickle
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Experimento MLflow
mlflow.set_experiment("Heart_Disease_Prediction")
mlflow.sklearn.autolog()

def run_training():
    df = pd.read_csv("data/raw/synthetic_heart_disease_dataset.csv")

    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(columns="Heart_Disease")
    y = df["Heart_Disease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    with mlflow.start_run(run_name="LogReg_Baseline"):

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        print(f"Accuracy: {acc}")
        print(f"F1-score: {f1}")

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # guardar modelo final
        os.makedirs("models", exist_ok=True)
        with open("models/model.pkl", "wb") as f:
            pickle.dump(model, f)

if __name__ == "__main__":
    run_training()