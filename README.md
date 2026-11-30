# Credit Risk Scorecard

**Question:** who should a lender approve, and why?

Predicts next-month credit card default, picks an approval threshold from business costs,
explains decisions with SHAP and audits outcomes across sex and age.
A learning project, not a lending system.

## Data
[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients):
30,000 records, 23 features, CC BY 4.0. Download it, unzip, and put the `.xls` file in `data/`.

## Run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q tests
python train.py
streamlit run app.py
```

## Method
- 60% train, 20% validation, 20% test, stratified.
- Logistic regression baseline and gradient boosting; the better validation ROC-AUC is chosen.
- Threshold minimises cost on validation data (default: bad loan = 5, lost good customer = 1).
- Sex, age and marital status are not model inputs. Sex and age are used for the audit.
- SHAP explains the gradient boosting model, even if the baseline is chosen.

## Results
Held-out test set of 6,000 customers (about 22% defaulted).

| Model | Test ROC-AUC | Test PR-AUC | Brier |
|---|---|---|---|
| Logistic regression | 0.755 | 0.518 | 0.139 |
| Gradient boosting (chosen) | 0.788 | 0.575 | 0.132 |

At the chosen threshold of 0.14:

| Measure | Value |
|---|---|
| Approval rate | 46.4% |
| Defaulters caught | 82.2% |
| Cost per applicant | 0.551 |
| Cost if everyone is approved | 1.106 |
| Cost if everyone is rejected | 0.779 |

The trade-off is large: about 54% of applicants are rejected, and most of them would not have defaulted.

The cost curve is nearly flat around the minimum, so small changes in library versions can move the chosen threshold.

![App](docs/app.png)

**Fairness findings**
- Sex: approval 48.6% female, 43.0% male. Good applicants rejected: 43.5% female, 48.8% male.
- Age: good applicants aged 25 or under are rejected 62.2% of the time, against 41.1% for ages 26-35.
- Defaulters caught is similar for both sexes (81.7% female, 82.8% male), but higher for ages 25 or under (88.0%).
- These gaps, especially for age, need investigation before any real use. Sex and age are not model inputs, so other features may act as proxies.

![SHAP summary](docs/shap_summary.png)

## Limits
- Old data from one market (Taiwan, 2005); it will not transfer to Indian lending today.
- Only existing card holders, so it says nothing about new applicants.
- The costs are assumptions, not measured values.
- Leaving out sex and age does not guarantee fair outcomes; other features can act as proxies.
- SHAP shows what the model used, not what causes default.
- `EDUCATION` has rare or unclear codes that can move a score a lot; they should be checked and grouped.


---
*Initial code written with AI assistance; education-code cleanup and age-gap analysis by me*
