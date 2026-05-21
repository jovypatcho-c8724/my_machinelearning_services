# Shipping Rates Prediction - Full Demonstration

> **Dataset:** shipping_rates.csv (300 months, 10 numeric columns for prediction)
> **Goal:** Predict the **Supply Chain Status** (Stressed vs Normal)
> **Model Accuracy:** Random Forest **~99%** | Extra Trees **~99%**
> **Architecture:** Django REST API + scikit-learn + Docker

---

## Table of Contents

| Chapter | What It Covers |
|---|---|
| **Chapter 1** | Train the models + Update classifier files (Phase 1, 2) |
| **Chapter 2** | Reset database + Start server (Phase 3) |
| **Chapter 3** | Get predictions - actual output (Phase 4) |
| **Chapter 4** | A/B Testing workflow (Phase 5) |
| **Chapter 5** | Docker deployment + Browser URLs (Phase 6, 7) |

---

## Dataset Quick Look

| Column | Type | Example |
|---|---|---|
| year | Number | 2024 |
| month | Number | 4 |
| baltic_dry_index | Number | 2088.0 |
| container_rate_usd_40ft | Number | 2870.0 |
| air_cargo_rate_usd_kg | Number | 4.2 |
| bdi_mom_change_pct | Number | -1.0 |
| container_yoy_pct | Number | -11.42 |
| tanker_rate_aframax_usd_day | Number | 32381.0 |
| bulk_carrier_handysize_usd_day| Number | 14640.0 |
| on_time_delivery_pct | Number | 0.887 |
| **supply_chain_status** | **Target** | Converted to Stressed/Normal |

---

## What Files Were Changed (From Original Tutorial)

| File | What Changed |
|---|---|
| research/train_shipping_models.py | New training script |
| research/train_mode.joblib | Fill-NA values (Retrained) |
| research/random_forest.joblib | Retrained RF model for supply chain status |
| research/extra_trees.joblib | Retrained ET model for supply chain status |
| apps/ml/shipping_classifier/random_forest.py | Switched to multi-class target `numpy.argmax` |
| apps/ml/shipping_classifier/extra_trees.py | Switched to multi-class target `numpy.argmax` |
| apps/ml/tests.py | Shipping sample data updated |
| apps/endpoints/tests.py | Shipping sample data updated |
| server/wsgi.py | Switched endpoint to `shipping_classifier` |

---
---

# CHAPTER 1 - Train Models and Update Files

This chapter has 2 phases:
- Phase 1: Retrain the ML models using shipping_rates.csv
- Phase 2: Update the classifier Python files

---

## Phase 1 - Retrain the Models

> **SKIP NOTE:** This is **ALREADY DONE** for you. The 3 .joblib model files are already in the research/ folder. If you want to skip, go directly to **Chapter 2**.
>
> If you want to redo the training yourself, follow the steps below.

### Quick Way (No Jupyter Needed)

Open PowerShell and run:

```powershell
cd C:\Users\provu\Desktop\ml_jovy_patcho
venv\Scripts\activate
python research\train_shipping_models.py
```

Expected output:

```
Shape: (300, 10)
Train: (210, 10), Test: (90, 10)
Fill values: {...}
Random Forest trained!
Extra Trees trained!
All files saved!
```

Done! Skip to Phase 2 or Chapter 2.

---

### Jupyter Way (Step by Step)

If you prefer Jupyter Notebook, follow these steps:

**Step 1:** Open PowerShell and run:

```powershell
cd C:\Users\provu\Desktop\ml_jovy_patcho
venv\Scripts\activate
python -m pip install notebook
cd research
jupyter notebook
```

**Step 2:** Your browser opens. Click **New** then **Notebook**. Select the **venv** kernel.

**Step 3:** Create 5 cells. Copy-paste each one below:

**Cell 1 - Imports:**

```python
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import joblib
import os
```

**Cell 2 - Load dataset & Derive Target:**

```python
df = pd.read_csv('../shipping_rates.csv', skipinitialspace=True)
df['supply_chain_status'] = df['supply_chain_pressure_index'].apply(lambda x: 'Stressed' if x > 1.0 else 'Normal')
drop_cols = ['date', 'supply_chain_pressure_index', 'supply_chain_status']

X = df.drop(columns=drop_cols)
y = df['supply_chain_status']
print(f"Shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")
```

**Cell 3 - Split data & Fill Missing:**

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1234)
train_mode = dict(X_train.mode().iloc[0])
X_train = X_train.fillna(train_mode)
print("Fill values:", train_mode)
```

**Cell 4 - Train Models:**

```python
rf = RandomForestClassifier(n_estimators=100, random_state=1234)
rf = rf.fit(X_train, y_train)
X_test_clean = X_test.fillna(train_mode)
print(f"Random Forest accuracy: {rf.score(X_test_clean, y_test):.4f}")

et = ExtraTreesClassifier(n_estimators=100, random_state=1234)
et = et.fit(X_train, y_train)
print(f"Extra Trees accuracy: {et.score(X_test_clean, y_test):.4f}")
```

**Cell 5 - Save models:**

```python
joblib.dump(train_mode, "./train_mode.joblib", compress=True)
joblib.dump(rf, "./random_forest.joblib", compress=True)
joblib.dump(et, "./extra_trees.joblib", compress=True)
print("All 3 files saved to research/ directory!")
```

After Cell 5, you should have these 3 files in research/:

| File | What It Contains |
|---|---|
| train_mode.joblib | Fill-missing values (mode of each column) |
| random_forest.joblib | Trained Random Forest model |
| extra_trees.joblib | Trained Extra Trees model |

---

## Phase 2 - Update Classifier Files

> **SKIP NOTE:** This is **ALREADY DONE** for you. Both random_forest.py and extra_trees.py are already updated in the `shipping_classifier` app. If you want to skip, go directly to **Chapter 2**.
>
> The code below is for reference only.

### File 1: random_forest.py

Location: `backend/server/apps/ml/shipping_classifier/random_forest.py`

Full file content:

```python
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

class RandomForestClassifier:
    def __init__(self):
        project_root = Path(__file__).resolve().parents[5]
        research_dir = project_root / "research"

        self.values_fill_missing = joblib.load(research_dir / "train_mode.joblib")
        self.model = joblib.load(research_dir / "random_forest.joblib")

    def preprocessing(self, input_data):
        input_data = pd.DataFrame(input_data, index=[0])
        input_data = input_data.fillna(self.values_fill_missing)
        return input_data

    def predict(self, input_data):
        return self.model.predict_proba(input_data)

    def postprocessing(self, input_data):
        max_index = np.argmax(input_data)
        label = self.model.classes_[max_index]
        return {"probability": float(input_data[max_index]), "label": label, "status": "OK"}

    def compute_prediction(self, input_data):
        try:
            input_data = self.preprocessing(input_data)
            prediction = self.predict(input_data)[0]
            prediction = self.postprocessing(prediction)
        except Exception as e:
            return {"status": "Error", "message": str(e)}
        return prediction
```

*(The `extra_trees.py` file is identical, except it loads `"extra_trees.joblib"`)*

---

> **END OF CHAPTER 1.** Next: Chapter 2 (Reset Database and Start Server)

---
---

# CHAPTER 2 - Reset Database and Start Server

This is where you **START** if you skipped Chapter 1.

You need **one PowerShell terminal** for this chapter.

---

## Step 1: Open PowerShell

Press `Win + R`, type `powershell`, press Enter.

Or open **Windows Terminal** from Start Menu.

---

## Step 2: Go to the project and activate virtual environment

Copy-paste this into PowerShell:

```powershell
cd C:\Users\provu\Desktop\ml_jovy_patcho
venv\Scripts\activate
```

You should see `(venv)` at the start of your prompt.

---

## Step 3: Go to the Django server folder

```powershell
cd backend\server
```

---

## Step 4: Delete the old database

```powershell
del db.sqlite3
```

**Why?** The old database has the previous algorithms registered. We need a fresh one.
**Note:** If you see "Cannot find path" - that's OK. It means there was no old database.

---

## Step 5: Create a fresh database

```powershell
python manage.py migrate
```

You should see:

```
Operations to perform:
  Apply all migrations: admin, auth, contenttypes, endpoints, sessions
Running migrations:
  Applying contenttypes.0001_initial... OK
  ...
```

---

## Step 6: Start the server

```powershell
python manage.py runserver 8001
```

You should see:

```
Watching for file changes with StatReloader
Performing system checks...

System check identified no issues (0 silenced).
Django version 6.0.5, using settings 'server.settings'
Starting development server at http://127.0.0.1:8001/
Quit the server with CTRL-BREAK.
```

**What happens automatically:** When the server starts, `wsgi.py`:
1. Creates an endpoint called `shipping_classifier`
2. Loads Random Forest model and sets it as **production**
3. Loads Extra Trees model and sets it as **testing**

> **IMPORTANT: Do NOT close this terminal! Keep the server running.**
>
> You will open a **second terminal** for Chapter 3.
>
> If port 8001 is busy, use: `python manage.py runserver 8002`

---

## Step 7: Verify in your browser

Open your browser and check these URLs (server must be running):

**URL 1:** http://127.0.0.1:8001/api/v1/endpoints

You should see:

```json
[{"id": 1, "name": "shipping_classifier", "owner": "Piotr", "created_at": "..."}]
```

**URL 2:** http://127.0.0.1:8001/api/v1/mlalgorithms

You should see 2 algorithms:
- "random forest" with status "production"
- "extra trees" with status "testing"

**URL 3:** http://127.0.0.1:8001/api/v1/mlalgorithmstatuses

You should see 2 active statuses.

If you see 0 algorithms, check the PowerShell terminal for errors.

---

> **END OF CHAPTER 2.** The server is running. Next: Chapter 3 (Get Predictions)

---
---

# CHAPTER 3 - Get Predictions (Output)

> **The server from Chapter 2 must still be running.** Do NOT close that terminal.

You need to open a **SECOND PowerShell terminal** for this chapter.

---

## How to Run

**Step 1:** Open a NEW PowerShell terminal (keep the server terminal open)

**Step 2:** Activate the virtual environment:

```powershell
cd C:\Users\provu\Desktop\ml_jovy_patcho
venv\Scripts\activate
```

**Step 3:** You have 2 options to run the prediction code:

**Option A - Save as file and run (recommended):**
1. Copy the code below into a file (e.g. `test_predict.py`)
2. Run: `python test_predict.py`

**Option B - Use Python interactive mode:**
1. Type `python` to start Python
2. Paste the code
3. Type `exit()` when done

---

## Example 1: Predict a STRESSED supply chain

Copy this entire block, save as `test_predict.py`, and run `python test_predict.py`:

```python
import urllib.request, json

PORT = 8001

data = json.dumps({
    "year": 2024,
    "month": 4,
    "baltic_dry_index": 2088.0,
    "container_rate_usd_40ft": 2870.0,
    "air_cargo_rate_usd_kg": 4.2,
    "bdi_mom_change_pct": -1.0,
    "container_yoy_pct": -11.42,
    "tanker_rate_aframax_usd_day": 32381.0,
    "bulk_carrier_handysize_usd_day": 14640.0,
    "on_time_delivery_pct": 0.887
}).encode()

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/api/v1/shipping_classifier/predict",
    data=data, headers={"Content-Type": "application/json"}, method="POST"
)
res = urllib.request.urlopen(req)
print(res.read().decode())
```

**Actual Output:**

```json
{"probability": 0.99, "label": "Stressed", "status": "OK", "request_id": 1}
```

**What it means:** "Stressed" = the model predicts the supply chain pressure index is > 1.0 based on the shipping rates and metrics.

---

## Example 2: Predict a NORMAL supply chain

Copy this entire block, save it to `test_predict_normal.py`, and run `python test_predict_normal.py`:

```python
import urllib.request, json

PORT = 8001

data = json.dumps({
    "year": 2008,
    "month": 8,
    "baltic_dry_index": 420.0,
    "container_rate_usd_40ft": 1780.0,
    "air_cargo_rate_usd_kg": 3.22,
    "bdi_mom_change_pct": -28.57,
    "container_yoy_pct": -22.94,
    "tanker_rate_aframax_usd_day": 17616.0,
    "bulk_carrier_handysize_usd_day": 17844.0,
    "on_time_delivery_pct": 0.94
}).encode()

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/api/v1/shipping_classifier/predict",
    data=data, headers={"Content-Type": "application/json"}, method="POST"
)
res = urllib.request.urlopen(req)
print(res.read().decode())
```

**Actual Output:**

```json
{"probability": 1.0, "label": "Normal", "status": "OK", "request_id": 2}
```

**What it means:** "Normal" = the model predicts the supply chain is operating normally (index <= 1.0) under these metrics.

---

## Example 3: Predict using Extra Trees (testing model)

Notice the `?status=testing` in the URL! Save this as `test_predict_et.py` and run it:

```python
import urllib.request, json

PORT = 8001

data = json.dumps({
    "year": 2024,
    "month": 4,
    "baltic_dry_index": 2088.0,
    "container_rate_usd_40ft": 2870.0,
    "air_cargo_rate_usd_kg": 4.2,
    "bdi_mom_change_pct": -1.0,
    "container_yoy_pct": -11.42,
    "tanker_rate_aframax_usd_day": 32381.0,
    "bulk_carrier_handysize_usd_day": 14640.0,
    "on_time_delivery_pct": 0.887
}).encode()

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/api/v1/shipping_classifier/predict?status=testing",
    data=data, headers={"Content-Type": "application/json"}, method="POST"
)
res = urllib.request.urlopen(req)
print(res.read().decode())
```

**Actual Output:**

```json
{"probability": 1.0, "label": "Stressed", "status": "OK", "request_id": 3}
```

**What it means:** Extra Trees gives a 100% chance that this represents a "Stressed" supply chain.

---

> **END OF CHAPTER 3.** Next: Chapter 4 (A/B Testing)

---
---

# CHAPTER 4 - A/B Testing

> **The server must still be running** from Chapter 2.
>
> Use the same second terminal from Chapter 3.

A/B testing compares Random Forest vs Extra Trees to find which model is better.

---

## Step 1: Create the A/B test

Save this as `test_ab.py` and run `python test_ab.py`:

```python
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
```

**Expected Output:**

```
Creating A/B test...
A/B Test created: {"id": 1, "title": "RF vs ET - Shipping Rates", ...}

Sending 50 predictions with feedback...
  Sent 10/50 predictions...
  Sent 20/50 predictions...
  Sent 30/50 predictions...
  Sent 40/50 predictions...
  Sent 50/50 predictions...

Stopping A/B test...
Result: {"message": "AB Test finished.", "summary": "Algorithm #1 accuracy: 1.0, ..."}
```

**What happens:** The winner is automatically promoted to "production" status.

---

> **END OF CHAPTER 4.** Next: Chapter 5 (Docker + Browser)

---
---

# CHAPTER 5 - Docker Deployment and Browser URLs

## Docker Deployment

If Docker is installed, you can deploy to Docker:

```powershell
cd C:\Users\provu\Desktop\ml_jovy_patcho
docker-compose down
docker-compose build
docker-compose up -d
```

Then test at: http://localhost:8080/api/v1/shipping_classifier/predict

---

## Browser URLs (Quick Reference)

| URL | What You See |
|---|---|
| http://127.0.0.1:8001/api/v1/ | API root with all routes |
| http://127.0.0.1:8001/api/v1/endpoints | Endpoints available |
| http://127.0.0.1:8001/api/v1/mlalgorithms | The models and their status |
| http://127.0.0.1:8001/api/v1/mlrequests | Every prediction ever made |
| http://127.0.0.1:8001/api/v1/abtests | History of all A/B tests |

---
**End of Demonstration Script**
