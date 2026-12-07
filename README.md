# Tata Play Subscriber Retention – Support Copilot

## Project Overview

The objective of this project is to identify subscribers who are likely to churn, understand their behaviour, estimate potential revenue loss and recommend suitable retention offers.

The project also includes a Support Copilot that classifies customer tickets, extracts relevant information, answers policy-related questions and generates personalized retention briefs.

**Technologies used:** Python, Pandas, NumPy, SQL, SQLite, Scikit-learn, LangChain, Pydantic, ChromaDB and Joblib.

---

# Part A — Data Cleaning, Exploratory Data Analysis and SQL

## Data Cleaning

The raw datasets were examined for missing values, duplicate records, inconsistent categorical values, invalid numerical values and incorrect data types.

The following cleaning operations were performed:

- Removed duplicate subscriber and recharge records.
- Standardized city names, payment modes, recharge status and auto-renew values.
- Handled invalid age and recharge amount values.
- Removed recharge records associated with invalid subscriber IDs.
- Converted numerical and date columns into appropriate data types.
- Preserved missing modelling values for training-set imputation.

The cleaned subscriber dataset contains **2,400 records**.

## Exploratory Data Analysis

The analysis focused on subscriber tenure, viewing behaviour, recharge patterns, support calls, subscription plans and churn.

- Subscribers with shorter tenure tend to be more vulnerable to churn.
- Frequent support calls and failed recharges are useful indicators of customer dissatisfaction.
- Viewing-related features contain overlapping information, which can lead to multicollinearity.
- Churn prediction requires more than accuracy because the dataset is imbalanced.

## SQL Analysis

The cleaned datasets were loaded into SQLite as three tables: `subscribers`, `recharges` and `plans`.

The four SQL queries are available in `sql/queries.sql`.

### Q1. Revenue by Plan

An INNER JOIN was used to combine the recharge, subscriber and plan tables. Revenue was calculated using successful recharge transactions.

**Reference results:**

| **plan_name** | **total_revenue_inr** | **avg_recharge_inr** | **subscriber_count** |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Premium generates the highest total revenue, while Premium Plus has the highest average recharge amount. The Premium plan result can be cross-verified using pandas groupby.

### Q2. Subscribers Who Never Successfully Recharged

| **Metric** | **Reference count** |
|---|---:|
| Subscribers without successful recharges | 76 |
| Subscribers with zero tenure | 68 |
| Subscribers with non-zero tenure | 8 |

An INNER JOIN would silently exclude these 76 subscribers because they do not have matching successful recharge records. A LEFT JOIN preserves all subscribers and allows unmatched records to be identified using IS NULL.

### Q3. Ranking Within a City

RANK(), DENSE_RANK() and ROW_NUMBER() were used to rank subscribers based on their total successful recharge amount within each city.

| **City** | **RANK = 1** | **ROW_NUMBER = 1** |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |
| **Total** | **42** | **7** |

ROW_NUMBER() = 1 returns exactly one subscriber per city.

**Kolkata — first four rows:**

| **subscriber_id** | **total_inr** | **RANK** | **DENSE_RANK** | **ROW_NUMBER** |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For selecting exactly one top spender per city, I would use ROW_NUMBER(), with subscriber_id as the tie-breaker. RANK() and DENSE_RANK() assign rank 1 to every tied subscriber, which would return multiple subscribers in cities with ties.

### Q4. Running Total for TP00010

| **Metric** | **Reference result** |
|---|---:|
| Subscriber ID | TP00010 |
| Successful recharge transactions | 5 |
| Final running total | INR 2,490 |

The running total is calculated by ordering successful recharge transactions by recharge_date and recharge_id. This helps track the subscriber's cumulative spending over time.

---

# Part B — Churn Prediction You Can Trust

## 1. Problem Framing

| **Question** | **Answer** |
|---|---|
| What decision does the prediction support? | Identifying subscribers who require retention attention. |
| Who acts on the prediction? | The retention team, by contacting subscribers and offering suitable benefits. |
| What is the target variable? | churned |
| What type of problem is it? | Supervised binary classification. |
| What is the cost of an incorrect prediction? | Missing a churner costs INR 1,200, while offering an unnecessary retention deal costs INR 300. |

### Class Distribution

| **Class** | **Subscribers** | **Percentage** |
|---|---:|---:|
| Non-churned | 1,886 | 78.58% |
| Churned | 514 | 21.42% |
| **Total** | **2,400** | **100%** |

The dataset is imbalanced, so accuracy alone is not sufficient to evaluate the model. Precision, recall, F1-score and business cost are more meaningful for this problem.

## 2. Feature Engineering

Three additional features were derived from recharge history as of 31 March 2026.

| **Feature** | **Description** |
|---|---|
| n_success_6m | Number of successful recharges in the last six months. |
| n_failed_6m | Number of failed recharges in the last six months. |
| recency_days | Number of days since the last successful recharge. |

| **Metric** | **Count** |
|---|---:|
| Total subscribers | 2,400 |
| Numerical features | 12 |
| Categorical features | 4 |
| Total model features | 16 |
| Missing recency values | 76 |

Subscribers without recharge history were assigned zero for successful and failed recharge counts. Recency was left missing when no successful recharge existed.

The feature engineering logic was moved into `features.py` so that model training and retention brief generation use the same calculations.

## 3. Train, Validation and Test Split

| **Dataset** | **Records** | **Churners** | **Percentage** |
|---|---:|---:|---:|
| Training | 1,440 | 308 | 60% |
| Validation | 480 | 103 | 20% |
| Test | 480 | 103 | 20% |

- Training data is used to learn model parameters and perform cross-validation.
- Validation data is used for model comparison and threshold selection.
- Test data is reserved for final evaluation.

Stratified splitting was used to preserve the churn class distribution across all three datasets.

## 4. Data Leakage

The following features were identified as leakage columns:

- closure_request_logged
- next_cycle_recharge_inr

These columns contain information that would not be available at the time of prediction.

**Reference leakage experiment:**

| **Model** | **Validation accuracy** | **Validation F1** |
|---|---:|---:|
| Random Forest with leakage | 0.983 | 0.961 |
| Random Forest without leakage | Approximately 0.82 | Approximately 0.51 |

Although the model with leakage achieves better performance, it cannot be used in a real-world scenario because it has access to future information. Removing leakage features provides a more realistic estimate of model performance.

## 5. Data Preprocessing

| **Feature type** | **Preprocessing technique** |
|---|---|
| Numerical | Median imputation and StandardScaler |
| Categorical | Most-frequent imputation and OneHotEncoder |

Reference preprocessing statistics:

| **Metric** | **Value** |
|---|---:|
| Features after transformation | 31 |
| Median age learned by imputer | 38.0 |
| Training-set mean tenure | 22.65 |
| Full-data mean tenure | 22.46 |

The training-set mean differs from the full-data mean because preprocessing statistics are learned only from training records.

Preprocessing was integrated into the model pipelines to avoid data leakage.

## 6. Baseline Models and Overfitting

The majority-class baseline, Logistic Regression, Decision Tree and Random Forest were evaluated.

**Reference baseline results:**

| **Model** | **Validation accuracy** | **Validation F1** |
|---|---:|---:|
| Majority-class baseline | 0.785 | 0.000 |
| Logistic Regression | 0.833 | 0.560 |

The majority-class model achieves reasonable accuracy but fails to identify churners.

Unrestricted Decision Tree and Random Forest models achieve high training accuracy but lower validation performance, indicating overfitting.

Decision Tree depths from 1 to 10 were evaluated. As the depth increases, training accuracy improves, but validation performance may decline because the tree starts learning noise instead of generalizable patterns.

## 7. Hyperparameter Tuning

GridSearchCV with five-fold stratified cross-validation was used to tune both Logistic Regression and Random Forest.

| **Model** | **Parameter combinations** | **CV fits** |
|---|---:|---:|
| Logistic Regression | 5 | 25 |
| Random Forest | 45 | 225 |

### Best Parameters and Results

| **Parameter** | **Logistic Regression** | **Random Forest** |
|---|---:|---:|
| C | 100 | — |
| n_estimators | — | 100 |
| max_depth | — | 8 |
| max_features | — | 5 |
| Best CV F1 | 0.507 | 0.448 |
| CV standard deviation | 0.035 | 0.039 |

Logistic Regression achieved a higher cross-validation F1-score and lower standard deviation. This indicates that it performed more consistently across different training folds.

## 8. Cost-Based Threshold Selection

The threshold was evaluated between 0.10 and 0.90 in increments of 0.05.

**Business cost = (1,200 × False Negatives) + (300 × False Positives)**

| **Incorrect prediction** | **Business cost** |
|---|---:|
| False Negative | INR 1,200 |
| False Positive | INR 300 |

Missing a churner is four times more expensive than offering an unnecessary retention deal. Therefore, using the default threshold of 0.50 may not be the best business decision.

The saved Logistic Regression model uses a threshold of **0.20**.

## 9. Final Model Evaluation

The following table contains the assignment's reference test results for comparison.

| **Metric** | **Logistic Regression** | **Random Forest** |
|---|---:|---:|
| True Negatives | 275 | 311 |
| False Positives | 102 | 66 |
| False Negatives | 17 | 29 |
| True Positives | 86 | 74 |
| Precision | 0.457 | 0.529 |
| Recall | 0.835 | 0.718 |
| F1-score | 0.591 | 0.609 |
| Business cost | INR 51,000 | INR 54,600 |

### Business Cost Comparison — Reference

| **Strategy** | **Cost (INR)** |
|---|---:|
| No retention action | 123,600 |
| Offer retention to everyone | 113,100 |
| Logistic Regression | 51,000 |
| Random Forest | 54,600 |

### Selected Model

Logistic Regression was selected for the saved model. It achieved better cross-validation F1 and provides a more interpretable relationship between subscriber characteristics and churn risk.

The final model choice must also be supported by the actual validation-cost comparison, rather than test-set performance.

## 10. Model Explainability

The following features are important for understanding churn risk.

| **Feature** | **Reference coefficient direction** | **Business interpretation** |
|---|---|---|
| support_calls_90d | Positive | Frequent support calls may indicate unresolved customer issues. |
| tenure_months | Negative | Longer-tenure subscribers tend to be more loyal. |
| n_failed_6m | Positive | Repeated recharge failures may increase churn risk. |

Support calls, recharge recency and tenure are among the important features in the reference Random Forest model.

## 11. Model Persistence

The selected Logistic Regression pipeline and threshold were saved using Joblib.

| **Output file** | **Purpose** |
|---|---|
| outputs/churn_model.joblib | Stores the trained pipeline and threshold. |
| outputs/test_scores.csv | Stores subscriber IDs, churn probabilities and predicted churn labels. |

No imputer, scaler, encoder or threshold search used test records for fitting.

The order followed was training and cross-validation, validation-based threshold selection, and final test evaluation.

---

# Part C — Customer Segmentation and Revenue at Risk

## 1. Customer Segmentation

K-Means clustering was used to identify groups of subscribers with similar spending and behavioural characteristics.

The features used for clustering were tenure, weekly viewing hours and monthly recharge amount.

StandardScaler was applied before clustering to prevent features with larger numerical ranges from dominating the distance calculations.

The elbow method and silhouette score were evaluated for K values from 2 to 8.

**Selected number of clusters: K = 4**

## 2. Customer Segment Profiles

| **Segment ID** | **Segment name** | **Description** |
|---|---|---|
| 0 | Budget / Light Users | Subscribers with relatively low spending and engagement. |
| 1 | Loyal / Regular Users | Established subscribers with regular usage. |
| 2 | Premium Users | Subscribers with relatively high recharge amounts. |
| 3 | At-Risk Users | Subscribers with characteristics associated with higher churn risk. |

### At-Risk Users

| **Metric** | **Value** |
|---|---:|
| Subscriber count | 784 |
| Average tenure | 6.32 months |
| Average weekly viewing hours | 14.85 |
| Average monthly recharge | INR 513.51 |
| Churn rate | Approximately 33% |

This segment requires particular attention because of its relatively short tenure and high churn rate.

## 3. Multicollinearity

Viewing-related features are strongly correlated, particularly weekly viewing hours, HD viewing hours, sports viewing hours and the number of channels watched.

When several features contain similar information, Linear Regression coefficients can become unstable. Ridge and Lasso regularization were used to address this problem.

## 4. Next-Cycle Recharge Prediction

Three regression models were evaluated to predict the next-cycle recharge amount.

| **Model** | **Purpose** |
|---|---|
| Linear Regression | Baseline model without regularization. |
| Ridge Regression | Reduces coefficient instability using L2 regularization. |
| Lasso Regression | Performs feature selection using L1 regularization. |

Model performance was evaluated using R², MAE and RMSE.

## 5. Lasso Feature Selection

The following features were identified in the reported zero-coefficient results:

- tenure_months
- hours_watched_per_week
- channels_watched

Lasso reduces less useful or redundant feature coefficients to zero, which helps simplify the model.

## 6. Ridge Coefficient Stability

Coefficient stability was evaluated using five different samples containing 80% of the training records.

| **Metric** | **Value** |
|---|---:|
| Number of experiments | 5 |
| Training sample fraction | 80% |
| Ridge alpha used in stability experiment | 30 |
| Ridge coefficient standard deviation | 0.896 |

Ridge regularization helps reduce coefficient sensitivity when predictors are highly correlated.

## 7. Revenue at Risk

Revenue at risk was calculated by combining the churn probability from Part B with the predicted next recharge amount from Ridge Regression.

**Revenue at Risk = Churn Probability × Predicted Next Recharge Amount**

The subscribers were sorted in descending order of revenue at risk, and the top 15 were selected for retention attention.

This approach considers both the likelihood of churn and the potential financial loss instead of prioritizing subscribers based only on churn probability.

### Priority Subscriber Distribution

| **Segment** | **Subscribers** |
|---|---:|
| Premium Users | 7 |
| At-Risk Users | 7 |
| Loyal / Regular Users | 1 |
| Budget / Light Users | 0 |
| **Total** | **15** |

Premium Users account for nearly half of the priority list, showing that high-value subscribers can also require proactive retention attention.

### Output Files

| **File** | **Description** |
|---|---|
| outputs/segments.csv | Subscriber segment assignments. |
| outputs/retention_priority.csv | Top 15 subscribers ranked by revenue at risk. |

---

# Part D — Support Copilot

## 1. Reliable LLM Client

A reusable LLM client was developed using the supplied offline mock API.

The client handles authentication, HTTP response validation, token-limit warnings and rate-limit retries using exponential backoff.

### API Demonstrations

| **Test case** | **Result** |
|---|---|
| Missing authorization | HTTP 401 |
| Incorrect URL | HTTP 404 |
| Insufficient token limit | finish_reason = length |
| Name question without history | I do not know your name. |
| Name question with history | Your name is Asha. |

### Rate-Limit Handling

| **Metric** | **Count** |
|---|---:|
| Successful requests | 30 |
| Recovered rate limits | 3 |
| Total API calls | 33 |

All 30 requests completed successfully. Only HTTP 429 responses were retried, while authentication and URL errors were handled separately.

The conversation-history demonstration also shows that the model depends on the messages supplied in each request rather than remembering previous requests automatically.

## 2. Support Ticket Classification

The support tickets were classified into four categories: billing, signal, plan_change and cancellation.

Out of 150 tickets, 146 were readable.

### Prompt Comparison

| **Prompt** | **Valid labels** | **Correct predictions** | **Accuracy** |
|---|---:|---:|---:|
| Weak prompt | 0 | 0 | 0% |
| Strong zero-shot | 146 | 123 | 84.25% |
| Few-shot | 146 | 142 | 97.26% |

Few-shot prompting improved accuracy by 13.01 percentage points compared with strong zero-shot prompting.

The weak prompt failed because it did not clearly restrict the response to one valid category. Providing explicit instructions and labelled examples improved both response format and classification accuracy.

### Misclassified Tickets

| **Ticket ID** | **Actual category** | **Predicted category** |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

- T0041: The mention of a successful recharge distracted the model from the actual plan-change request.
- T0094: The model focused on the picture-freezing issue instead of the cancellation request.
- T0110 and T0136: The model failed to understand the negation in “I do not want to cancel.”

These errors could be reduced in a production model by adding examples involving negation, multiple intents and primary-intent identification.

Detailed reasoning for every ticket would increase token usage and response time. Returning only the required label is more efficient for this task.

**Output:** `outputs/ticket_classification.csv`

## 3. Structured Ticket Extraction

Pydantic was used to validate structured information extracted from support tickets.

| **Field** | **Validation rule** |
|---|---|
| subscriber_id | Optional string |
| category | One of the five supported categories |
| urgency | Integer between 1 and 5 |
| wants_refund | Boolean |

### Validation Demonstrations

| **Input** | **Result** |
|---|---|
| urgency = "3" | Converted to integer 3 |
| urgency = 9 | less_than_equal error |
| category = "refund" | literal_error |

### Extraction Results

| **Metric** | **Count** |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Valid after two retries | 0 |
| Total valid records | 146 |
| Manual review | 4 |
| Refund requests | 31 |
| Valid records with missing subscriber ID | 75 |

**Final extraction success rate: 97.33%**

### First-Attempt Failures

| **Failure type** | **Count** |
|---|---:|
| Invalid JSON or conversational response | 12 |
| Invalid urgency | 6 |
| Invalid category | 10 |
| Unreadable ticket | 4 |
| **Total** | **32** |

Validation retries recovered 28 out of 32 initial failures, improving the extraction success rate from 78.67% to 97.33%.

### Manual Review Tickets

- T0018
- T0059
- T0104
- T0141

These tickets contained unreadable input and could not be recovered through validation retries. Sending them for manual review is safer than generating unsupported information.

### API Usage

| **Metric** | **Count** |
|---|---:|
| Logical extraction attempts | 186 |
| Recovered rate limits | 23 |
| Total API calls | 209 |

**Output:** `outputs/ticket_extractions.jsonl`

## 4. Retrieval-Augmented Policy Assistant

The policy assistant uses ChromaDB and the all-MiniLM-L6-v2 embedding model to retrieve relevant policy information before generating an answer.

### Chunk Configuration

| **Parameter** | **Value** |
|---|---:|
| Chunk size | 400 characters |
| Chunk overlap | 60 characters |
| Top-K | 3 |
| Similarity metric | Cosine similarity |

### Document Chunk Distribution

| **Policy document** | **Chunks** |
|---|---:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| **Total** | **13** |

### Retrieval Evaluation

| **Metric** | **Result** |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Top-1 retrieval hits | 12/12 |
| Top-3 retrieval hits | 12/12 |
| Keyword baseline hits | 9/12 |
| Semantic retrieval accuracy | 100% |
| Keyword baseline accuracy | 75% |

Semantic retrieval performed better because it considers the meaning of the question rather than relying only on matching words. This helps retrieve relevant policies even when customers use different wording.

### Similarity Threshold

| **Metric** | **Similarity** |
|---|---:|
| Minimum answerable similarity | 0.333993 |
| Maximum answerable similarity | 0.636555 |
| Mean answerable similarity | 0.513531 |
| Maximum unanswerable similarity | 0.303702 |
| Selected threshold | 0.3188475 |
| Separation margin | 0.030291 |

### Unanswerable Questions

| **Question topic** | **Top-1 similarity** |
|---|---:|
| Cricket | 0.069392 |
| Paneer | -0.046615 |
| Student discount | 0.295445 |
| International roaming | 0.303702 |

The international roaming question came closest to being incorrectly accepted because its terminology overlaps with subscription and service-related policies.

The separation margin is only about 0.03, so changes in the embedding model or question wording could affect borderline results.

Questions below the threshold receive the following response without calling the LLM:

> I don't have enough information to answer that.

### Grounded vs. Ungrounded Answers

| **Metric** | **Result** |
|---|---:|
| Expected facts present in top-3 chunks | 12/12 |
| Correct grounded answers | 12/12 |
| Correct ungrounded answers | 0/12 |
| Correct fallback responses | 4/4 |
| Unique ungrounded responses | 1 |

The ungrounded model returned the same invented response for every question:

> As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.

This demonstrates why providing relevant policy context is important. Without grounding, the model can generate confident but unsupported information.

### Chunk Size Comparison

| **Chunk size** | **Overlap** | **Total chunks** | **Facts in top-3** | **Correct answers** |
|---:|---:|---:|---:|---:|
| 400 | 60 | 13 | 12/12 | 12/12 |
| 200 | 30 | 25 | 11/12 | 8/12 |

Smaller chunks can separate important policy conditions from their corresponding actions or time limits. This results in incomplete context and can cause incorrect answers even when part of the expected information is retrieved.

The 400-character chunk size with 60-character overlap was retained for the final Copilot.

**Output:** `outputs/rag_eval.csv`

## 5. Retention Copilot

The Retention Copilot combines the SQLite database, saved churn model, customer segments, revenue-at-risk priority list and policy retrieval system.

For each of the 15 priority subscribers, the Copilot retrieves subscriber information, recalculates the churn probability, identifies the risk band, retrieves relevant policy chunks and generates a validated retention recommendation.

### Risk Band Definition

| **Risk band** | **Churn probability** |
|---|---|
| High | At least 0.40 |
| Medium | At least 0.20 but below 0.40 |
| Low | Below 0.20 |

### Probability Consistency

The shared feature engineering function was used to ensure consistency between training and inference.

For subscriber TP00909:

| **Metric** | **Probability** |
|---|---:|
| Original probability | 0.9322367773684181 |
| Rescored probability | 0.9322367773684181 |
| Difference | 0.0 |

All 15 subscriber probabilities matched the saved model probabilities to four decimal places.

### Retention Policy Rules

| **Risk band** | **Condition** | **Recommended action** |
|---|---|---|
| High | Failed recharges >= 3 | Auto-renew setup call and 7-day grace extension. |
| High | Failed recharges below 3 and tenure >= 12 months | 15% loyalty discount on the next three recharges. |
| High | Remaining High-risk subscribers | Free add-on pack for 2 months. |
| Medium / Low | Any condition | No retention offer; continue monitoring. |

The rules are evaluated in this order to ensure subscribers receive the correct offer.

### Subscriber-Level Results

| **Subscriber ID** | **Probability** | **Tenure** | **Failed recharges** | **Recommendation** |
|---|---:|---:|---:|---|
| TP00909 | 0.932237 | 27 | 5 | Auto-renew |
| TP02346 | 0.960745 | 52 | 4 | Auto-renew |
| TP00798 | 0.959025 | 13 | 3 | Auto-renew |
| TP02228 | 0.732435 | 22 | 1 | Loyalty discount |
| TP00453 | 0.778352 | 6 | 1 | Free add-on |
| TP00986 | 0.856779 | 0 | 0 | Free add-on |
| TP02317 | 0.593252 | 34 | 2 | Loyalty discount |
| TP01015 | 0.541086 | 16 | 2 | Loyalty discount |
| TP00061 | 0.742141 | 0 | 0 | Free add-on |
| TP00834 | 0.880486 | 10 | 2 | Free add-on |
| TP00437 | 0.906221 | 1 | 0 | Free add-on |
| TP01620 | 0.694926 | 5 | 1 | Free add-on |
| TP01548 | 0.464885 | 34 | 2 | Loyalty discount |
| TP00667 | 0.945186 | 7 | 1 | Free add-on |
| TP02113 | 0.868408 | 50 | 3 | Auto-renew |

### Risk Band Distribution

| **Risk band** | **Count** |
|---|---:|
| High | 15 |
| Medium | 0 |
| Low | 0 |
| **Total** | **15** |

### Recommended Action Distribution

| **Recommended action** | **Count** | **Percentage** |
|---|---:|---:|
| Auto-renew setup call and grace extension | 4 | 26.67% |
| 15% loyalty discount | 4 | 26.67% |
| Free add-on pack for 2 months | 7 | 46.67% |
| No retention offer | 0 | 0% |

### Final Validation Results

| **Metric** | **Result** |
|---|---:|
| Total subscribers | 15 |
| Probability consistency checks | 15/15 |
| Valid retention briefs | 15/15 |
| Manual review | 0 |
| Policy-compliant recommendations | 15/15 |
| Correct policy source | 15/15 |
| Logical LLM attempts | 15 |
| Recovered rate limits | 1 |
| Total API calls | 16 |

All 15 briefs cited `retention_offers_policy.txt` and complied with the retention rules.

### Comparison With Reference Results

| **Metric** | **Reference** | **Actual** |
|---|---:|---:|
| High risk | 13 | 15 |
| Medium risk | 2 | 0 |
| Auto-renew offer | 4 | 4 |
| Loyalty discount | 4 | 4 |
| Free add-on pack | 5 | 7 |
| No retention offer | 2 | 0 |
| Valid briefs | 15 | 15 |

The reference implementation uses Random Forest, whereas my implementation uses Logistic Regression. This results in a different churn probability distribution and therefore different risk-band and recommendation counts.

However, all 15 probabilities were consistent with the saved model, and every recommendation followed the retention policy.

**Output:** `outputs/retention_briefs.jsonl`

---

# Final Project Summary

| **Component** | **Result** |
|---|---|
| Clean subscriber records | 2,400 |
| Selected churn model | Logistic Regression |
| Selected threshold | 0.20 |
| Logistic Regression CV F1 | 0.507 |
| Customer segments | 4 |
| Priority subscribers | 15 |
| Few-shot classification accuracy | 97.26% |
| Structured extraction success | 97.33% |
| Semantic retrieval accuracy | 100% |
| Grounded policy answer accuracy | 100% |
| Unanswerable question rejection | 100% |
| Valid retention briefs | 15/15 |
| Retention policy compliance | 100% |

# Limitations and Next Steps

## Limitations

- The project uses synthetic data, which may not fully represent real customer behaviour.
- The churn model is evaluated using a single prediction period.
- The LLM is a deterministic offline mock, so the results may differ when using a real language model.
- The policy evaluation dataset contains only 16 questions.
- The retrieval threshold has a narrow separation margin of approximately 0.03.
- The retention priority list is generated from test-set subscribers rather than a separate production population.
- All 15 priority subscribers belong to the High-risk category, so Medium- and Low-risk recommendations require additional testing.
- The actual impact of the recommended offers on customer retention has not been measured.

## Next Steps

- Evaluate the churn model using additional historical periods.
- Improve model performance and evaluate probability calibration.
- Expand the ticket classification and policy evaluation datasets.
- Integrate a real LLM and evaluate its accuracy, latency and cost.
- Develop a dashboard for the retention and customer support teams.
- Introduce automated testing, monitoring and policy updates.
- Include human approval before applying retention offers.
- Measure the effectiveness of retention offers through controlled business experiments.

## Conclusion

This project helped me understand how Machine Learning and Generative AI can work together to solve a business problem.

Rather than focusing only on model accuracy, the project considers business costs, customer behaviour, potential revenue loss and policy compliance.

The final Copilot successfully generated 15 validated retention recommendations, demonstrating how predictive models and retrieval-based language models can be integrated into a single decision-support system.