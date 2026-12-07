from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import confusion_matrix


from features import (
    build_features,
    numeric_features,
    categorical_features,
    FEATURE_COLUMNS
)

data = build_features()

X = data[FEATURE_COLUMNS]
y = data["churned"]

# --------------------------------------------------
# 10. SPLIT DATA INTO TRAIN, VALIDATION AND TEST
# --------------------------------------------------

# First split: 80% remaining, 20% test
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Second split: 75% train, 25% validation (of the remaining 80%)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

# --------------------------------------------------
# 11. CHECK RESULTS
# --------------------------------------------------

print("\nMissing recency values:")
print(data["recency_days"].isna().sum())

print("\nDataset split:")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

print("\nChurners in each dataset:")
print("Training:", y_train.sum())
print("Validation:", y_val.sum())
print("Test:", y_test.sum())

# --------------------------------------------------
# PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
        ('numeric',numeric_pipeline,numeric_features),
        ('categorical', categorical_pipeline, categorical_features)
        ])

# Fit the preprocessor on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation data
X_val_transformed = preprocessor.transform(X_val)

print("\nPREPROCESSING RESULTS")

print("Number of output features:", len(preprocessor.get_feature_names_out()))

# Check missing values after transformation
if hasattr(X_train_transformed, "toarray"):
    transformed_values = X_train_transformed.data
else:
    transformed_values = X_train_transformed

print("Missing values after transformation:",
      np.isnan(transformed_values).sum())

# --------------------------------------------------
# LEARNED MEDIAN AGE
# --------------------------------------------------

numeric_imputer = (preprocessor.named_transformers_["numeric"].named_steps["imputer"])

age_index = numeric_features.index("age")

median_age = numeric_imputer.statistics_[age_index]

print("Learned median age:", median_age)

# --------------------------------------------------
# COMPARE SCALER MEAN WITH FULL DATA MEAN
# --------------------------------------------------

scaler = (
    preprocessor.named_transformers_["numeric"]
    .named_steps["scaler"]
)

tenure_index = numeric_features.index("tenure_months")

training_mean = scaler.mean_[tenure_index]
full_data_mean = data["tenure_months"].mean()

print("Training tenure mean:", round(training_mean, 2))
print("Full data tenure mean:", round(full_data_mean, 2))

# --------------------------------------------------
# LEAKAGE EXPERIMENT
# --------------------------------------------------

# These two columns are NOT included used in the final model
leakage_numeric = numeric_features + [
    "next_cycle_recharge_inr"
]

leakage_categorical = categorical_features + [
    "closure_request_logged"
]

# Change next_cycle_recharge_inr to numeric
data["next_cycle_recharge_inr"] = pd.to_numeric(
    data["next_cycle_recharge_inr"],
    errors="coerce"
)

leakage_features = leakage_numeric + leakage_categorical

X_leakage = data[leakage_features]

# Use exactly the same train/validation/test split
X_train_leak = X_leakage.loc[X_train.index]
X_val_leak = X_leakage.loc[X_val.index]

#Preprocess leakage features
preprocessor_leak = ColumnTransformer([
    ('numeric_leak', numeric_pipeline, leakage_numeric),
    ('categorical_leak', categorical_pipeline, leakage_categorical)
])

# Random Forest with leakage
leakage_model = Pipeline([
    ("preprocessor", preprocessor_leak),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

leakage_model.fit(X_train_leak, y_train)

leak_predictions = leakage_model.predict(X_val_leak)

leak_accuracy = accuracy_score(y_val, leak_predictions)
leak_f1 = f1_score(y_val, leak_predictions)

print("\nLEAKAGE MODEL RESULTS")
print("Accuracy:", round(leak_accuracy, 3))
print("Churn F1:", round(leak_f1, 3))

# --------------------------------------------------
# MODEL WITHOUT LEAKAGE
# --------------------------------------------------

normal_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

normal_model.fit(X_train, y_train)

normal_predictions = normal_model.predict(X_val)

normal_accuracy = accuracy_score(y_val, normal_predictions)
normal_f1 = f1_score(y_val, normal_predictions)
print("\nMODEL WITHOUT LEAKAGE")
print("Accuracy:", round(normal_accuracy, 2))
print("Churn F1:", round(normal_f1, 2))

#--------------------------------------------------
# BASELINE MODEL
#--------------------------------------------------

# Always predict 0 (subscriber stays)
baseline_predictions = np.zeros(len(y_val))

baseline_accuracy = accuracy_score(y_val, baseline_predictions)
baseline_f1 = f1_score(
    y_val, baseline_predictions, zero_division=0
)

print("\nBASELINE MODEL")
print("Accuracy:", round(baseline_accuracy, 3))
print("Churn F1:", round(baseline_f1, 3))

# --------------------------------------------------
# LOGISTIC REGRESSION
# --------------------------------------------------

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("Accuracy:", round(
    accuracy_score(y_val, logistic_predictions), 3
))
print("Precision:", round(
    precision_score(y_val, logistic_predictions), 3
))
print("Recall:", round(
    recall_score(y_val, logistic_predictions), 3
))
print("F1:", round(
    f1_score(y_val, logistic_predictions), 3
))

#--------------------------------------------------
# DECISION TREE
#--------------------------------------------------

decision_tree_model = Pipeline([
    ('processor', preprocessor),
    ('model', DecisionTreeClassifier(random_state=42))
])

decision_tree_model.fit(X_train,y_train)

decision_tree_train_predictions = decision_tree_model.predict(X_train)
decision_tree_val_predictions = decision_tree_model.predict(X_val)
                                                            
print("\nDECISION TREE")
print("Training accuracy:", round(
    accuracy_score(y_train, decision_tree_train_predictions), 3
))
print("Validation F1:", round(
    f1_score(y_val, decision_tree_val_predictions), 3
))

# --------------------------------------------------
# 22. DECISION TREE DEPTH EXPERIMENT
# --------------------------------------------------

depth_results = []

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(max_depth=depth,random_state=42))
    ])

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    val_predictions = depth_model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_f1 = f1_score(
        y_val, val_predictions
    )

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": round(train_accuracy, 3),
        "validation_f1": round(val_f1, 3)
    })

depth_df = pd.DataFrame(depth_results)
print("\nDECISION TREE DEPTH RESULTS")
print(depth_df.to_string(index=False))

#--------------------------------------------------
#LOGESSTIC REGRESSION WITH GRID SEARCH
#--------------------------------------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logistic_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)
logistic_best = logistic_search.best_estimator_
logistic_features = logistic_best.named_steps["preprocessor"].get_feature_names_out()
coefficients = logistic_best.named_steps["model"].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": logistic_features,
    "coefficient": coefficients
})

print("\nSelected Feature Coefficients")
print(
    coefficient_df[
        coefficient_df["feature"].str.contains(
            "support_calls_90d|tenure_months|n_failed_6m"
        )
    ]
)
print("\nLOGISTIC REGRESSION GRID SEARCH")
print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_,3))
best_index = logistic_search.best_index_
print("CV F1 standard deviation:", round(logistic_search.cv_results_["std_test_score"][best_index],3))

# RANDOM FOREST GRID SEARCH

rf_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)
rf_best = rf_search.best_estimator_
feature_names = rf_best.named_steps["preprocessor"].get_feature_names_out()
importances = rf_best.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print(importance_df.head(5))

print("\nRANDOM FOREST GRID SEARCH")
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_,3))
best_index = rf_search.best_index_
print("CV F1 standard deviation:", round(rf_search.cv_results_["std_test_score"][best_index],3))

#--------------------------------------------------
# FIND BEST THRESHOLD USING VALIDATION SET
#--------------------------------------------------

def find_best_threshold(model, X_val, y_val):
   probabilities = model.predict_proba(X_val)
   thresholds = np.round(np.arange(0.1, 0.91, 0.05),2)
   results = []
   for threshold in thresholds:
       predictions = (probabilities[:, 1] >= threshold).astype(int)
       tn, fp, fn, tp = confusion_matrix(y_val, predictions, labels=[0, 1]).ravel()
       cost = (1200 * fn) + (300 * fp)
       results.append(
           {'threshold': threshold, 
            'cost': cost,
            'TN': tn,
            'FP': fp,
            'FN': fn,
            'TP': tp,
            'precision': precision_score(y_val, predictions, zero_division=0),
            'recall' : recall_score(y_val, predictions, zero_division=0),
            'f1' : f1_score(y_val, predictions, zero_division=0)
           }
       )
   results_df = pd.DataFrame(results)
   best_result = results_df.sort_values(['cost','threshold']).iloc[0]
   return results_df, best_result

#LOGISTIC RESULT

logistic_result, best_logistic = find_best_threshold(logistic_search.best_estimator_, X_val, y_val)
print('\nLOGISTIC REGRESSION BEST RESULTS')
print(logistic_result.to_string(index=False))
print('Best Logistic result: ', best_logistic)

#RANDOM FOREST RESULT

rf_result, best_rf = find_best_threshold(rf_search.best_estimator_, X_val, y_val)
print('\nRANDOM FOREST BEST RESULTS')
print(rf_result.to_string(index=False))
print('Best Random Forest result: ',best_rf)

# Logistic model test Results
selected_model = logistic_search.best_estimator_
selected_threshold = 0.20
test_probabilities = selected_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()
test_cost = (1200 * fn) + (300 * fp)
print("\fLOGISTIC TEST RESULTS")
print("Test rows:", len(y_test))
print("Actual churners:", int(y_test.sum()))
print("Actual non-churners:", int((y_test == 0).sum()))

print("\nConfusion Matrix")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\nMetrics")
print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions))
print("Recall:", recall_score(y_test, test_predictions))
print("F1:", f1_score(y_test, test_predictions))
print("Test business cost: Rs.", test_cost)
print("No-action cost: Rs.", 1200 * y_test.sum())
print("Offer-everyone cost: Rs.", 300 * (len(y_test) - y_test.sum()))

# Random Forest test evaluation

rf_test_probabilities = rf_search.best_estimator_.predict_proba(X_test)[:, 1]
rf_test_predictions = (
    rf_test_probabilities >= best_rf["threshold"]
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, rf_test_predictions, labels=[0, 1]
).ravel()

print("\nRANDOM FOREST TEST RESULTS")
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
print("Precision:", precision_score(y_test, rf_test_predictions))
print("Recall:", recall_score(y_test, rf_test_predictions))
print("F1:", f1_score(y_test, rf_test_predictions))
print("Business Cost:", 1200 * fn + 300 * fp)

# SAVE TEST PREDICTIONS
output_path = Path('outputs')
output_path.mkdir(parents=True, exist_ok=True)
test_scores = pd.DataFrame({
    'subscriber_id':data.loc[X_test.index, 'subscriber_id'].values,
    'churn_probability': test_probabilities,
    'churned': test_predictions
})
test_scores.to_csv(output_path/'test_scores.csv', index=False)

# SAVE MODEL AND THRESHOLD
# Save model and threshold
joblib.dump(
    {
        "model": selected_model,
        "threshold": selected_threshold
    },
    "outputs/churn_model.joblib"
)

# Reload
loaded = joblib.load("outputs/churn_model.joblib")

loaded_model = loaded["model"]
loaded_threshold = loaded["threshold"]

# Verify predictions
original_predictions = (selected_model.predict_proba(X_test)[:, 1]>= selected_threshold).astype(int)

reloaded_predictions = (loaded_model.predict_proba(X_test)[:, 1]>= loaded_threshold).astype(int)

print("Predictions identical:", np.array_equal(original_predictions, reloaded_predictions)
)