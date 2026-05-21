import requests
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = "http://127.0.0.1:8001/api/v1"

# Step 1: Create A/B test (algorithm 1 = RF, algorithm 2 = ET)
print("Creating A/B test...")
response = requests.post(f"{BASE}/abtests", json={
    "title": "RF vs ET - Shipping Rates",
    "created_by": "demo_user",
    "parent_mlalgorithm_1": 1,
    "parent_mlalgorithm_2": 2
})
ab_test = response.json()
print("A/B Test created:", ab_test)
ab_test_id = ab_test["id"]

# Step 2: Send 50 predictions with correct answers as feedback
df = pd.read_csv('shipping_rates.csv', skipinitialspace=True)
df['supply_chain_status'] = df['supply_chain_pressure_index'].apply(lambda x: 'Stressed' if x > 1.0 else 'Normal')
drop_cols = ['date', 'supply_chain_pressure_index', 'supply_chain_status']
X = df.drop(columns=drop_cols)
y = df['supply_chain_status']

_, X_test, _, y_test = train_test_split(X, y, test_size=0.3, random_state=1234)

print("\nSending 50 predictions with feedback...")
for i in range(50):
    input_data = dict(X_test.iloc[i])
    input_data = {k: (None if str(v) == 'nan' else v) for k, v in input_data.items()}
    correct_label = y_test.iloc[i]

    r = requests.post(
        f"{BASE}/shipping_classifier/predict?status=ab_testing",
        json=input_data
    ).json()

    requests.put(
        f"{BASE}/mlrequests/{r['request_id']}",
        json={"feedback": correct_label}
    )

    if (i + 1) % 10 == 0:
        print(f"  Sent {i+1}/50 predictions...")

# Step 3: Stop the A/B test and see the winner
print("\nStopping A/B test...")
result = requests.post(f"{BASE}/stop_ab_test/{ab_test_id}").json()
print("Result:", result)
