import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)

def main():
    params = load_params()
    df = pd.read_csv("data/interim/cleaned.csv")

    # Separate target
    y = df["income"]
    X = df.drop("income", axis=1)

    # Scale only numeric features
    num_cols = X.select_dtypes(include=["int64"]).columns
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    # Combine back
    df_processed = pd.concat([X, y], axis=1)

    df_processed.to_csv("data/processed/processed.csv", index=False)

if __name__ == "__main__":
    main()