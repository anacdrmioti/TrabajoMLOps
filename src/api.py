from fastapi import FastAPI
import pickle
import pandas as pd

app = FastAPI()

# cargar modelo
with open("models/RandomForest_Tuned.pkl", "rb") as f:
    model = pickle.load(f)


@app.post("/predict")
def predict(data: dict):

    # convertir input a dataframe
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=model.feature_names_in_, fill_value=0)

    # predicción
    pred = model.predict(df)[0]

    return {
        "prediction": int(pred)
    }