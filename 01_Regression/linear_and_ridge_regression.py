"""Regression comparison: Linear, Ridge, and Lasso on the Diabetes dataset."""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_regressors() -> None:
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "Lasso (alpha=0.1)": Lasso(alpha=0.1),
    }

    print("=== Regression Model Comparison (Diabetes Dataset) ===")
    print(f"{'Model':<20} | {'MAE':>7} | {'RMSE':>7} | {'R2':>7}")
    print("-" * 50)
    for name, estimator in models.items():
        # Always scale inside a Pipeline to prevent data leakage
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = r2_score(y_test, preds)
        print(f"{name:<20} | {mae:7.2f} | {rmse:7.2f} | {r2:7.4f}")


if __name__ == "__main__":
    evaluate_regressors()
