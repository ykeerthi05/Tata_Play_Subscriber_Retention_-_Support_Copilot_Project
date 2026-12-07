import pandas as pd

path1 = 'data\\raw\\subscribers.csv'
path2 = 'data\\raw\\recharges.csv'
path3 = 'data\\raw\\plans.csv'

plans = pd.read_csv(path3)


subscribers = pd.read_csv(path1)
rows = subscribers.shape[0]
duplicates = subscribers.duplicated().sum()
first_col = subscribers.columns[0]
unique_ids = subscribers[first_col].nunique()
age_outside_vals = subscribers['age'].apply(lambda x: x <= 10 or x >= 100).sum()
dist_city_vals = subscribers['city'].nunique()
distinct_auto_renew = subscribers['auto_renew'].nunique()
nulls_dict = {}
  
for col in subscribers.columns: 
  has_nulls = subscribers[col].isna()
    
  if has_nulls.any():
    nulls_dict[col] = subscribers[col].isna().sum()
    percent = nulls_dict[col] / rows * 100
    keys = list(nulls_dict.keys())
    
print(f"subscribers - {rows} rows, {duplicates} exact duplicate rows, {unique_ids} distinct {first_col}, {nulls_dict.get(keys[0])} blank {keys[0]}," 
      f" {age_outside_vals} {keys[0]} values outside 10–100, {nulls_dict.get(keys[1])} blank {keys[1]}, {dist_city_vals} distinct raw city spellings,"
      f" {distinct_auto_renew} auto-renew spellings, {nulls_dict.get(keys[2])} blank {keys[2]}")
print(f"Percentage of blank {keys[0]}: {nulls_dict.get(keys[0]) / rows * 100:.2f}%"
      f"Percentage of blank {keys[1]}: {nulls_dict.get(keys[1]) / rows * 100:.2f}%"
      f"Percentage of blank {keys[2]}: {nulls_dict.get(keys[2]) / rows * 100:.2f}%")


recharges = pd.read_csv(path2)
rows = recharges.shape[0]
first_col = recharges.columns[0]
dist_ids = recharges[first_col].nunique()
dups = recharges.duplicated().sum()
  
non_int_mask = pd.to_numeric(recharges['amount_inr'], errors='coerce').isna()
non_int_rows = recharges[non_int_mask]
dist_status = recharges['status'].nunique()
count = recharges[~recharges['subscriber_id'].isin(pd.read_csv(path1)['subscriber_id'])]

print(f"recharges - {rows} rows, {dups} exact duplicate rows, {dist_ids} distinct {first_col}, {non_int_rows.shape[0]} non-integer amount_inr values that are not plain numbers, {dist_status} distinct raw status values,"
      f" {count.shape[0]} rows whose subscriber_id does not exist in subscribers.csv")



def clean_subscribers(subscribers):
  subscribers = subscribers.drop_duplicates()
  subscribers['city'] = subscribers['city'].str.lower().str.strip()
  city_mapping = {
    'bangalore': 'bengaluru',
    'delhi': 'new delhi',
    'bombay': 'mumbai',
    'calcutta': 'kolkata',
    'madras': 'chennai',
    'hyd': 'hyderabad'
    }
  subscribers['city'] = subscribers['city'].replace(city_mapping)
  subscribers['auto_renew'] = subscribers['auto_renew'].str.lower().str.strip()
  auto_renew_mapping = {
    'y': 'yes',
    'n': 'no'
    }
  subscribers['auto_renew'] = subscribers['auto_renew'].replace(auto_renew_mapping)
#    Turn every age outside 10–100 into a missing value.
  subscribers['age'] = subscribers['age'].apply(lambda x: x if 10 < x <= 100 else None)
  count = subscribers['age'].isna().sum()
  percent = (subscribers["churned"] == 1).sum() /len(subscribers) * 100
  print(f"subscribers - {count} age values outside 10–100 have been turned into missing values," 
        f"{percent:.2f}% of subscribers have churned")
  subscribers.to_csv("data\\clean\\subscribers.csv", index=False)
  return subscribers


def clean_recharges(recharges,subscribers):
  recharges = recharges.drop_duplicates()
  recharges = recharges.loc[recharges["subscriber_id"].isin(subscribers["subscriber_id"])].copy()
  recharges['status'] = recharges['status'].str.lower()
  monthly_recharge_map = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
  replacement_amounts = recharges["subscriber_id"].map(monthly_recharge_map)
  non_numeric = pd.to_numeric(recharges['amount_inr'], errors='coerce')
  recharges['amount_inr'] = non_numeric.fillna(replacement_amounts)
  recharges['amount_inr'] = pd.to_numeric(recharges['amount_inr'])
  recharges['recharge_date'] = pd.to_datetime(recharges['recharge_date'])
  inr = recharges['amount_inr'].dtype
  success_vals = recharges[recharges['status'] == 'success'].shape[0]
  failed_vals = recharges[recharges['status'] == 'failed'].shape[0]
  pending_vals = recharges[recharges['status'] == 'pending'].shape[0]
  total_successful_recharge_sum = recharges[recharges['status'] == 'success']['amount_inr'].sum()
  print(f"{len(replacement_amounts)} and {inr} status success {success_vals}, failed {failed_vals}," 
        f"pending {pending_vals}; total successful recharge amount INR {total_successful_recharge_sum}")
  recharges.to_csv("data\\clean\\recharges.csv", index=False)
  return recharges

def save_cleaned_plans(plans):
  print(plans.shape)
  print(plans.isna().sum())
  plans.info()
  plans.to_csv('data\\clean\\plan.csv')
  return plans

#Calling the cleaning functions

subscribers_cleaned = clean_subscribers(subscribers)
recharges_cleaned = clean_recharges(recharges,subscribers_cleaned)
plans_saved = save_cleaned_plans(plans)