import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score
import joblib

def evaluate_all(trained_models, X_test, y_test, X_scaled, y):
    results = []
    best_score, best_name = -999, ""
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        cv = cross_val_score(model, X_scaled, y, cv=5, scoring='r2').mean()
        results.append({"Model": name, "R2": round(r2,4),
                        "MAE": round(mae,4), "RMSE": round(rmse,4),
                        "CV_R2": round(cv,4)})
        if r2 > best_score:
            best_score, best_name = r2, name
    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    joblib.dump(trained_models[best_name], "models/best_model.pkl")
    results_df.to_csv("models/results.csv", index=False)
    print(f"Best Model: {best_name} | R2 = {best_score:.4f}")
    return results_df, best_name
