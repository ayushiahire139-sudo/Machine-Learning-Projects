"""End-to-end leak-free Scikit-learn Pipeline with ColumnTransformer and GridSearchCV."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_synthetic_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Create a small mixed-type tabular dataset (numeric + categorical)."""
    df = pd.DataFrame(
        {
            "age": [21, 25, 32, 45, 23, 38, 50, 29, 41, 27, 35, 48, 22, 31, 44, 26],
            "income_k": [30, 48, 65, 90, 35, 72, 110, None, 85, 42, 68, 95, 33, 60, 88, 50],
            "city": ["Pune", "Mumbai", "Nashik", "Pune", "Nashik", "Mumbai", "Pune", "Pune",
                     "Mumbai", "Nashik", "Pune", "Mumbai", "Nashik", "Pune", "Mumbai", "Nashik"],
        }
    )
    y = pd.Series([0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0], name="target")
    return df, y


def main() -> None:
    X, y = build_synthetic_dataset()
    numeric_cols = ["age", "income_k"]
    categorical_cols = ["city"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])

    full_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    param_grid = {"clf__n_estimators": [50, 100], "clf__max_depth": [2, 4]}
    search = GridSearchCV(full_pipe, param_grid=param_grid, cv=3, scoring="accuracy")
    search.fit(X_train, y_train)

    print("=== End-to-End Pipeline & GridSearchCV ===")
    print("Best params   :", search.best_params_)
    print(f"CV Accuracy   : {search.best_score_:.4f}")
    print(f"Test Accuracy : {search.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
