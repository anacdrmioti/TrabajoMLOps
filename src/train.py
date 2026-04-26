import os
import pickle
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Heart_Disease_Prediction")
mlflow.sklearn.autolog()


def evaluate_model(model, run_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=run_name):

        # entrenamiento
        model.fit(X_train, y_train)

        # predicción
        preds = model.predict(X_test)

        # métricas
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        print(f"\n--- {run_name} ---")
        print(f"Accuracy: {acc}")
        print(f"F1-score: {f1}")

        # logging manual extra
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # guardar modelo localmente
        os.makedirs("models", exist_ok=True)

        model_name = run_name + ".pkl"
        model_path = os.path.join("models", model_name)

        with open(model_path, "wb") as f:
            pickle.dump(model, f)


def run_training():
    # cargar dataset
    df = pd.read_csv("data/raw/synthetic_heart_disease_dataset.csv")

    # encoding variables categóricas
    df = pd.get_dummies(df, drop_first=True)

    # features / target
    X = df.drop(columns="Heart_Disease")
    y = df["Heart_Disease"]

    # train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # =========================
    # RUN 1 → Logistic Regression
    # =========================

    logreg_model = LogisticRegression(
        max_iter=1000
    )

    evaluate_model(
        model=logreg_model,
        run_name="LogReg_Baseline",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    # =========================
    # RUN 2 → Random Forest
    # =========================

    rf_model_v1 = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    evaluate_model(
        model=rf_model_v1,
        run_name="RandomForest_v1",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    # =========================
    # RUN 3 → Random Forest tuned
    # =========================

    rf_model_v2 = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        random_state=42
    )

    evaluate_model(
        model=rf_model_v2,
        run_name="RandomForest_Tuned",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )


if __name__ == "__main__":
    run_training()