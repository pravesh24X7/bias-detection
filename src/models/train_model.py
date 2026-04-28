import pandas as pd
import yaml
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)

def main():
    params = load_params()
    df = pd.read_csv(params["data"]["processed_path"])

    X = df.drop("income", axis=1)
    y = df["income"]
    A = df["gender"]

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A,
        test_size=params["model"]["test_size"],
        random_state=params["model"]["random_state"],
        stratify=y
    )

    models = {
        "logreg": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "svc": SVC(probability=True),
        "xgb": XGBClassifier(use_label_encoder=False, eval_metric="logloss")
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"{name} Accuracy:", acc)
        joblib.dump(model, f"models/{name}.joblib")

if __name__ == "__main__":
    main()