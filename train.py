"""Train both models, choose on validation data, report once on test data."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, TARGET, fairness_table, load_data, make_features, split, threshold_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/default of credit card clients.xls")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--cost-bad-loan", type=float, default=5.0)
    ap.add_argument("--cost-lost-customer", type=float, default=1.0)
    ap.add_argument("--synthetic", action="store_true", help="mark results as test-only")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    train, val, test = split(load_data(args.data))
    X_train, X_val, X_test = (make_features(d) for d in (train, val, test))
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=1.0, early_stopping=False, random_state=SEED),
    }
    val_auc = {}
    for name, model in models.items():
        model.fit(X_train, train[TARGET])
        val_auc[name] = roc_auc_score(val[TARGET], model.predict_proba(X_val)[:, 1])
    best = max(val_auc, key=val_auc.get)

    costs = (args.cost_bad_loan, args.cost_lost_customer)
    val_table = threshold_table(val[TARGET], models[best].predict_proba(X_val)[:, 1], *costs)
    threshold = float(val_table.loc[val_table.cost_per_applicant.idxmin(), "threshold"])

    results = {}
    for name, model in models.items():
        p = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "validation_roc_auc": round(float(val_auc[name]), 4),
            "test_roc_auc": round(float(roc_auc_score(test[TARGET], p)), 4),
            "test_pr_auc": round(float(average_precision_score(test[TARGET], p)), 4),
            "test_brier": round(float(brier_score_loss(test[TARGET], p)), 4),
        }
    p_test = models[best].predict_proba(X_test)[:, 1]
    test_table = threshold_table(test[TARGET], p_test, *costs)
    at = test_table.loc[(test_table.threshold - threshold).abs().idxmin()]
    summary = {
        "synthetic_data": args.synthetic,
        "chosen_model": best,
        "threshold": threshold,
        "costs": {"bad_loan": costs[0], "lost_customer": costs[1]},
        "test_at_threshold": {k: round(float(at[k]), 4) for k in
                              ["approval_rate", "recall_defaulters", "cost_per_applicant"]},
        "test_cost_if_everyone_approved": round(float(test[TARGET].mean() * costs[0]), 4),
        "models": results,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    test_table.to_csv(out / "thresholds.csv", index=False)
    fairness_table(test, p_test, threshold).round(4).to_csv(out / "fairness.csv", index=False)

    # SHAP explains the boosted model (values are in log-odds)
    explainer = shap.TreeExplainer(models["gradient_boosting"])
    sample = X_test.sample(min(1000, len(X_test)), random_state=SEED)
    shap.summary_plot(explainer.shap_values(sample), sample, show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150)
    plt.close()

    joblib.dump({"models": models, "best": best, "threshold": threshold,
                 "test": test.reset_index(drop=True), "synthetic": args.synthetic},
                out / "model.joblib")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
