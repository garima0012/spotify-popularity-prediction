from src.data_preprocessing import load_data, clean_data
from src.feature_engineering import engineer_features, split_features_target
from src.model_training import train_all
from src.evaluate import evaluate_all

URL = "https://raw.githubusercontent.com/YBI-Foundation/Dataset/main/Spotify%20Music.csv"

if __name__ == "__main__":
    print("Starting Spotify Popularity Prediction Pipeline")
    df = load_data(URL)
    df = clean_data(df)
    df = engineer_features(df)
    X, y = split_features_target(df)
    trained, X_train, X_test, y_train, y_test, scaler = train_all(X, y)
    X_scaled = scaler.transform(X)
    results, best = evaluate_all(trained, X_test, y_test, X_scaled, y)
    print(results.to_string(index=False))
