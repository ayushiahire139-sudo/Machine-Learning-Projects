"""Classification benchmark on the Breast Cancer Wisconsin dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def compare_classifiers() -> None:
    X, y = load_breast_cancer(return_X_y=True)
    # Use stratify=y so train/test class balance matches the full dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", random_state=42))]),
    }

    print("=== Classification Comparison (Breast Cancer Dataset) ===")
    print(f"{'Model':<22} | {'Accuracy':>8} | {'F1 Score':>8}")
    print("-" * 46)
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        print(f"{name:<22} | {acc:8.4f} | {f1:8.4f}")


if __name__ == "__main__":
    compare_classifiers()
