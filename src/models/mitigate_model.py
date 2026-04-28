import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from fairlearn.reductions import ExponentiatedGradient, DemographicParity

def main():
    df = pd.read_csv("data/processed/processed.csv")

    X = df.drop("income", axis=1)
    y = df["income"]
    A = df["gender"]

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    A_train_bin = A_train.apply(lambda x: 1 if x == "Male" else 0)

    models = {
        "logreg": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "svc": SVC(probability=True),
        "xgb": XGBClassifier(use_label_encoder=False, eval_metric="logloss")
    }

    for name, base_model in models.items():
        mitigator = ExponentiatedGradient(
            estimator=base_model,
            constraints=DemographicParity()
        )

        mitigator.fit(X_train, y_train, sensitive_features=A_train_bin)

        joblib.dump(mitigator, f"models/{name}_fair.joblib")

if __name__ == "__main__":
    main()