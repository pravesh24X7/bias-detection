import joblib
import yaml
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from fairlearn.metrics import (
    demographic_parity_difference,
    equalized_odds_difference
)

def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def compute_metrics(y_test, preds, A_test_bin):
    dp = demographic_parity_difference(y_test, preds, sensitive_features=A_test_bin)
    eo = equalized_odds_difference(y_test, preds, sensitive_features=A_test_bin)

    male_rate = np.mean(preds[A_test_bin == 1])
    female_rate = np.mean(preds[A_test_bin == 0])
    di = female_rate / male_rate if male_rate != 0 else 0

    return dp, eo, di, male_rate, female_rate


def plot_metrics(baseline, fair):
    labels = ["DP", "EO", "DI"]
    baseline_vals = [baseline["dp"], baseline["eo"], baseline["di"]]
    fair_vals = [fair["dp"], fair["eo"], fair["di"]]

    x = np.arange(len(labels))

    plt.figure()
    plt.bar(x - 0.2, baseline_vals, width=0.4, label="Baseline")
    plt.bar(x + 0.2, fair_vals, width=0.4, label="Fair Model")

    plt.xticks(x, labels)
    plt.ylabel("Metric Value")
    plt.title("Fairness Metrics Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/fairness_comparison.png", dpi=300)
    plt.close()


def plot_group_rates(male_rate, female_rate, male_rate_fair, female_rate_fair):
    labels = ["Male", "Female"]

    baseline_vals = [male_rate, female_rate]
    fair_vals = [male_rate_fair, female_rate_fair]

    x = np.arange(len(labels))

    plt.figure()
    plt.bar(x - 0.2, baseline_vals, width=0.4, label="Baseline")
    plt.bar(x + 0.2, fair_vals, width=0.4, label="Fair Model")

    plt.xticks(x, labels)
    plt.ylabel("Positive Prediction Rate")
    plt.title("Group-wise Prediction Rates")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/group_rates.png", dpi=300)
    plt.close()


def plot_tradeoff(acc_baseline, acc_fair, dp_baseline, dp_fair):
    labels = ["Baseline", "Fair Model"]
    acc = [acc_baseline, acc_fair]
    dp = [dp_baseline, dp_fair]

    fig, ax1 = plt.subplots()

    ax1.bar(labels, acc, alpha=0.6)
    ax1.set_ylabel("Accuracy")

    ax2 = ax1.twinx()
    ax2.plot(labels, dp, marker='o')
    ax2.set_ylabel("Demographic Parity")

    plt.title("Accuracy vs Fairness Trade-off")
    plt.tight_layout()
    plt.savefig("reports/figures/tradeoff.png", dpi=300)
    plt.close()


def plot_multi_model(results):
    import matplotlib.pyplot as plt

    metrics = ["accuracy", "dp", "eo", "di"]
    models = sorted(list(set([r["model"] for r in results])))

    for metric in metrics:
        plt.figure()

        baseline_vals = [r[metric] for r in results if r["type"] == "baseline"]
        fair_vals = [r[metric] for r in results if r["type"] == "fair"]

        x = range(len(models))

        plt.bar([i - 0.2 for i in x], baseline_vals, width=0.4, label="Baseline")
        plt.bar([i + 0.2 for i in x], fair_vals, width=0.4, label="Fair")

        plt.xticks(x, models)
        plt.title(f"{metric.upper()} Comparison Across Models")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"reports/figures/{metric}_comparison.png", dpi=300)
        plt.close()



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

    A_test_bin = A_test.apply(lambda x: 1 if x == "Male" else 0)

    models = ["logreg", "rf", "svc", "xgb"]
    results = []

    for name in models:
        # ---------------- BASELINE ----------------
        model = joblib.load(f"models/{name}.joblib")
        preds = model.predict(X_test)

        dp, eo, di, _, _ = compute_metrics(y_test, preds, A_test_bin)
        acc = accuracy_score(y_test, preds)

        results.append({
            "model": name,
            "type": "baseline",
            "accuracy": acc,
            "dp": dp,
            "eo": eo,
            "di": di
        })

        # ---------------- FAIR ----------------
        fair_model = joblib.load(f"models/{name}_fair.joblib")
        preds_fair = fair_model.predict(X_test)

        dp_fair, eo_fair, di_fair, _, _ = compute_metrics(y_test, preds_fair, A_test_bin)
        acc_fair = accuracy_score(y_test, preds_fair)

        results.append({
            "model": name,
            "type": "fair",
            "accuracy": acc_fair,
            "dp": dp_fair,
            "eo": eo_fair,
            "di": di_fair
        })

    # ---------------- SAVE ONCE ----------------
    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=4)

    # ---------------- PRINT ----------------
    print("\nFinal Results:")
    for r in results:
        print(r)

    # ---------------- PLOT ----------------
    plot_multi_model(results)

if __name__ == "__main__":
    main()