import sqlite3
import pandas as pd


subscribers = pd.read_csv('data\\clean\\subscribers.csv')
recharges = pd.read_csv('data\\clean\\recharges.csv')
plans = pd.read_csv('data\\clean\\plans.csv')

conn = sqlite3.connect('data\\tataplay.db')

subscribers.to_sql('subscribers', conn, if_exists='replace', index=False)
recharges.to_sql('recharges', conn, if_exists='replace', index=False)
plans.to_sql('plans', conn, if_exists='replace', index=False)

# print("All three tables saved successfully!")



def sql(query):
    return pd.read_sql_query(query,conn)

# print(sql("SELECT * FROM subscribers LIMIT 5"))
# print(sql("SELECT * FROM recharges LIMIT 5"))
# print(sql("SELECT * FROM plans LIMIT 5"))

# print(sql("SELECT pl.plan_name, COUNT(DISTINCT re.subscriber_id) as subscriber_count, SUM(re.amount_inr) as total_revenue, " \
# "ROUND(AVG(re.amount_inr), 2) as avr_revenue FROM recharges as re INNER JOIN subscribers as subs ON " \
# "re.subscriber_id = subs.subscriber_id INNER JOIN plans as pl ON subs.plan_id = pl.plan_id " \
# "WHERE re.status = 'success' GROUP BY pl.plan_name  ORDER BY total_revenue;"))

print(sql("SELECT COUNT(*) AS total_subscribers, SUM(CASE WHEN subs.tenure_months = 0 THEN 1 ELSE 0 END)"\
        "AS zero_tenure_subscribers FROM subscribers as subs LEFT JOIN" \
" recharges as re ON subs.subscriber_id = re.subscriber_id AND re.status = 'success'" \
" WHERE re.recharge_id IS NULL;"))

print(sql("SELECT MAX(recharge_date) FROM recharges WHERE status = 'success';"))
conn.close()
