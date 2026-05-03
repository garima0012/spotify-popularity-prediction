import joblib
import pandas as pd

def predict(input_data: dict):
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    df = pd.DataFrame([input_data])
    X = scaler.transform(df)
    prediction = model.predict(X)[0]
    print(f"Predicted Popularity Score: {prediction:.2f} / 100")
    return prediction
