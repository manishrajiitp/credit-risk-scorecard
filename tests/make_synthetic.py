"""Random data with the UCI column names, ONLY to check that the code runs."""
import sys
import numpy as np
import pandas as pd

def make(n=3000, seed=0):
    r = np.random.default_rng(seed)
    d = {"LIMIT_BAL": r.integers(1, 80, n) * 10000, "SEX": r.integers(1, 3, n),
         "EDUCATION": r.integers(1, 5, n), "MARRIAGE": r.integers(1, 4, n),
         "AGE": r.integers(21, 70, n)}
    for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        d[c] = r.choice([-1, 0, 1, 2, 3], n, p=[.2, .55, .1, .1, .05])
    for i in range(1, 7):
        d[f"BILL_AMT{i}"] = r.integers(0, 200000, n)
        d[f"PAY_AMT{i}"] = r.integers(0, 20000, n)
    risk = -2 + 0.8 * np.maximum(d["PAY_0"], 0) + 0.3 * np.maximum(d["PAY_2"], 0)
    d["default payment next month"] = (r.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    return pd.DataFrame(d)

if __name__ == "__main__":
    make().to_csv(sys.argv[1], index=False)
