# Product brief: credit risk scorecard

**User:** a credit risk analyst at a lender who sets the approval policy.

**Problem:** approving too freely creates losses; rejecting too much loses good customers.

**Proposal:** a default probability per applicant, an adjustable threshold, the main reasons
behind each score, and a fairness view.

**Success measures**
- Lower cost per applicant than approving everyone and than the logistic baseline
- Defaulters caught at the chosen approval rate
- Gaps in approval and false rejection rates across groups, reviewed before any launch

**Trade-offs**
- Lower threshold: fewer bad loans, more good people rejected
- Boosting may score better; logistic regression is easier to explain and audit
- Dropping protected attributes may cost accuracy and still leave proxy bias

**Before real use:** recent local data, legal and regulatory review, human appeal route, drift monitoring.

**Not in scope:** setting credit limits or interest rates.
