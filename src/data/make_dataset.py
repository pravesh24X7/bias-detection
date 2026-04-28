import pandas as pd
import numpy as np
import yaml

def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)

def main():
    params = load_params()
    df = pd.read_csv(params["data"]["raw_path"])

    df = df.replace("?", np.nan).dropna()

    df["income"] = df["income"].apply(lambda x: 1 if ">50K" in x else 0)

    # df.to_csv(params["data"]["processed_path"], index=False)
    df.to_csv("data/interim/cleaned.csv", index=False)

if __name__ == "__main__":
    main()