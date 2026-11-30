"""Shared data loading, features and metrics."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "default"
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
PROTECTED = ["SEX", "AGE"]  # used only to audit fairness, never as model inputs
EXCLUDED = PROTECTED + ["MARRIAGE"]
SEED = 42


def load_data(path):
    path = str(path)
    if path.endswith((".xls", ".xlsx")):
        df = pd.read_excel(path, header=1)  # row 1 holds X1, X2, ...
    else:
        df = pd.read_csv(path)
    df = df.rename(columns={"default payment next month": TARGET})
    needed = ["LIMIT_BAL", "EDUCATION", *EXCLUDED, *PAY, *BILL, *PAID, TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[needed].copy()


def make_features(df):
    X = df.drop(columns=[TARGET, *EXCLUDED], errors="ignore").copy()
    limit = X["LIMIT_BAL"].clip(lower=1)
    X["utilisation"] = X["BILL_AMT1"] / limit
    X["months_late"] = (X[PAY] > 0).sum(axis=1)
    X["worst_delay"] = X[PAY].max(axis=1)
    billed = X[BILL].clip(lower=0).sum(axis=1)
    X["repaid_share"] = (X[PAID].sum(axis=1) / billed.where(billed > 0)).clip(0, 5).fillna(1)
    return X


def split(df):
    """60% train, 20% validation (picks threshold), 20% test (reported once)."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=SEED)
    return train, val, test


def threshold_table(y, p, cost_bad_loan=5.0, cost_lost_customer=1.0):
    """Reject when predicted default probability >= threshold."""
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for t in np.round(np.arange(0.02, 0.99, 0.01), 2):
        reject = p >= t
        missed = int((~reject & (y == 1)).sum())
        turned_away = int((reject & (y == 0)).sum())
        rows.append({
            "threshold": t,
            "approval_rate": (~reject).mean(),
            "recall_defaulters": reject[y == 1].mean(),
            "bad_loans_approved": missed,
            "good_applicants_rejected": turned_away,
            "cost_per_applicant": (missed * cost_bad_loan + turned_away * cost_lost_customer) / len(y),
        })
    return pd.DataFrame(rows)


def fairness_table(df, p, threshold):
    d = df[PROTECTED + [TARGET]].copy()
    d["approved"] = np.asarray(p) < threshold
    d["Sex"] = d["SEX"].map({1: "male", 2: "female"})
    d["Age band"] = pd.cut(d["AGE"], [0, 25, 35, 50, 200], labels=["<=25", "26-35", "36-50", "51+"])
    rows = []
    for attr in ["Sex", "Age band"]:
        for group, g in d.groupby(attr, observed=True):
            good, bad = g[g[TARGET] == 0], g[g[TARGET] == 1]
            rows.append({
                "attribute": attr,
                "group": str(group),
                "n": len(g),
                "actual_default_rate": g[TARGET].mean(),
                "approval_rate": g["approved"].mean(),
                "good_applicants_rejected_rate": (~good["approved"]).mean() if len(good) else np.nan,
                "defaulters_caught_rate": (~bad["approved"]).mean() if len(bad) else np.nan,
            })
    return pd.DataFrame(rows)
