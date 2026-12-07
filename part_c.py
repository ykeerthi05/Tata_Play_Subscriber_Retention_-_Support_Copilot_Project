import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

subscribers = pd.read_csv('data\\clean\\subscribers.csv')

X_cluster = subscribers[['tenure_months','hours_watched_per_week','monthly_recharge_inr']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)
results = []
for k in range(2,9):
    kMeans = KMeans(n_clusters=k , n_init=10, random_state=42)
    cluster = kMeans.fit_predict(X_scaled)
    inertia = kMeans.inertia_
    silhouette = silhouette_score(X_scaled, cluster)
    results.append({'k':k, 'inertia': inertia, 'silhouette_score': silhouette})
results_df = pd.DataFrame(results)
print(results_df)
# Elbow graph
plt.figure(figsize=(9,8))
plt.plot(results_df['k'], results_df['inertia'], marker='o')
plt.xlabel('Number of clusters(k)')
plt.ylabel('Inertia')
plt.title('Elbow method to find k')
plt.xticks(range(2,9))
plt.tight_layout()
plt.show()

#Choosen Cluster k as 4
kMeans = KMeans(n_clusters=4, n_init=10, random_state=42)
subscribers['segment_id'] = kMeans.fit_predict(X_scaled)
# Profile each cluster
cluster_profile = subscribers.groupby('segment_id').agg(
    customer_count= ('subscriber_id', 'count'),
    avg_tenure= ('tenure_months', 'mean'),
    avg_hours= ('hours_watched_per_week', 'mean'),
    avg_recharge= ('monthly_recharge_inr', 'mean'),
    churned_rate=('churned', 'mean')
).round(2)
cluster_profile['churned_rate'] = (cluster_profile['churned_rate'] * 100).round(2)
print(cluster_profile)

# Assign a new subscriber
new_subscriber = pd.DataFrame({
    'tenure_months' : [4],
    'hours_watched_per_week' : [15],
    'monthly_recharge_inr' : [520]
})
new_scaled = scaler.transform(new_subscriber)
distances = np.linalg.norm(kMeans.cluster_centers_ - new_scaled, axis=1)

print(f'Distances: {distances}')
print(f'Nearest cluster {distances.argmin()}')
print(f'Predicted cluster {kMeans.predict(new_scaled)[0]}')

#Save segment.csv
subscribers['segment_name'] = subscribers['segment_id'].map({
    0: 'Budget / Light Users',
    1: 'Loyal / Regular Users',
    2: 'Premium Users',
    3: 'At-Risk Users'
})
segment = subscribers[['subscriber_id', 'segment_id', 'segment_name']]
os.makedirs('outputs',exist_ok='True')
segment.to_csv('outputs/segments.csv', index=False)
print(segment.shape)
print(segment.head())

correlation_matrix = subscribers[['hours_watched_per_week','hd_hours_per_week',
                           'sports_hours_per_week','channels_watched']].corr()
print(correlation_matrix.round(3))

features = [
    'monthly_recharge_inr',
    'tenure_months',
    'hours_watched_per_week',
    'hd_hours_per_week',
    'sports_hours_per_week',
    'channels_watched',
    'support_calls_90d'
]

regression_data = subscribers[subscribers['churned'] == 0].copy()
X = regression_data[features]
y = regression_data['next_cycle_recharge_inr']
print("X shape:", X.shape)
print("y shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("X_train:", X_train.shape)
print("y_test:", y_test.shape)

# Linear Regression
linear_pipeline = Pipeline([('scaler', StandardScaler()),('model', LinearRegression())])

# Ridge pipeline
ridge_pipeline = Pipeline([('scaler', StandardScaler()),('model', Ridge())])

# Lasso pipeline
lasso_pipeline = Pipeline([('scaler', StandardScaler()),('model', Lasso(max_iter=10000))])
alpha = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Linear baseline
linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring='r2',
    n_jobs=-1,
)
linear_pipeline.fit(X_train, y_train)

# Ridge Tuning
ridge_grid = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid={'model__alpha': alpha},
    cv=5,
    scoring='r2',
    n_jobs=-1)
ridge_grid.fit(X_train,y_train)

# Lasso Tuning
lasso_grid = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={'model__alpha' : alpha},
    cv=5,
    scoring='r2',
    n_jobs=-1
)
lasso_grid.fit(X_train, y_train)
lasso_best = lasso_grid.best_estimator_
print('Linear CV R2 score', linear_cv_scores.mean())
print('Ridge best alpha', ridge_grid.best_params_)
print('Ridge CV R2 score', ridge_grid.best_score_)
print('Lasso best alpha', lasso_grid.best_params_)
print('Lasso CV R2 score', lasso_grid.best_score_)

models = {
    'Linear Regression': linear_pipeline,
    'Ridge Regression': ridge_grid.best_estimator_,
    'Lasso Regression': lasso_best
}

# Lasso feature selection
lasso_coefficients = pd.DataFrame({
    'Feature': features,
    'Coefficient': lasso_best.named_steps['model'].coef_
})
print(lasso_coefficients)

zero_features = lasso_coefficients[
    lasso_coefficients['Coefficient'] == 0
]['Feature'].tolist()

print("\nFeatures with exactly zero coefficients:")
print(zero_features)

results = []

for name, model in models.items():

    y_pred = model.predict(X_test)

    results.append({
        'Model': name,
        'R2': r2_score(y_test, y_pred),
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred))
    })

results_df = pd.DataFrame(results)

# Stability experiment

linear_coeff = []
ridge_coeff = []

for seed in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=seed)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ])

    linear_model.fit(X_sample, y_sample)

    linear_coeff.append(
        linear_model.named_steps['model'].coef_[
            features.index('hours_watched_per_week')
        ])

    # Ridge Regression
    ridge_model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', Ridge(alpha = 30))
    ])
    ridge_model.fit(X_sample, y_sample)
    
    ridge_coeff.append(
            ridge_model.named_steps['model'].coef_[
                features.index('hours_watched_per_week')
            ])

linear_std = np.std(linear_coeff)
ridge_std = np.std(ridge_coeff)

print("Linear Regression coefficient std:", round(linear_std,3))
print("Ridge Regression coefficient std:", round(ridge_std,3))

# Calculate At-risk
test_scores = pd.read_csv('outputs\\test_scores.csv')
test_subscribers = subscribers[subscribers['subscriber_id'].isin(test_scores['subscriber_id'])].copy()
test_subscribers = (
    test_scores[['subscriber_id']]
    .merge(test_subscribers, on='subscriber_id', how='left')
)
best_ridge = ridge_grid.best_estimator_

test_subscribers['predicted_next_recharge_inr'] = (
    best_ridge.predict(test_subscribers[features])
)
# Add churn probability from Part B
test_subscribers = test_subscribers.merge(
    test_scores[['subscriber_id', 'churn_probability']],
    on='subscriber_id',
    how='left'
)

test_subscribers['revenue_at_risk_inr'] = (
    test_subscribers['churn_probability'] *
    test_subscribers['predicted_next_recharge_inr']
)

retention_priority = (test_subscribers.sort_values(
    by='revenue_at_risk_inr',
    ascending=False)
).head(15)

retention_priority = retention_priority[
    [
        'subscriber_id',
        'churn_probability',
        'predicted_next_recharge_inr',
        'revenue_at_risk_inr',
        'segment_name',
        'churned'
    ]
]
retention_priority.to_csv('outputs/retention_priority.csv',index=False)

print(retention_priority)
print("\nTotal revenue at risk:",retention_priority['revenue_at_risk_inr'].sum())
print("\nActually churned:",retention_priority['churned'].sum())
print("\nOutput shape:", retention_priority.shape)

