import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import joblib
import os

# Load the dataset
df = pd.read_csv('../shipping_rates.csv', skipinitialspace=True)

# Derive classification target
# Stressed if supply_chain_pressure_index > 1.0 else Normal
df['supply_chain_status'] = df['supply_chain_pressure_index'].apply(lambda x: 'Stressed' if x > 1.0 else 'Normal')

# Drop non-predictive or target-derived columns
drop_cols = ['date', 'supply_chain_pressure_index', 'supply_chain_status']

# Separate features (X) and target (y)
X = df.drop(columns=drop_cols)
y = df['supply_chain_status']

print(f"Shape: {X.shape}")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1234
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Fill Missing Values
train_mode = dict(X_train.mode().iloc[0])
X_train = X_train.fillna(train_mode)
print("Fill values:", train_mode)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=1234)
rf = rf.fit(X_train, y_train)
print("Random Forest trained!")

# Train Extra Trees
et = ExtraTreesClassifier(n_estimators=100, random_state=1234)
et = et.fit(X_train, y_train)
print("Extra Trees trained!")

# Save All Models
joblib.dump(train_mode, "./train_mode.joblib",   compress=True)
joblib.dump(rf,         "./random_forest.joblib", compress=True)
joblib.dump(et,         "./extra_trees.joblib",   compress=True)
print("All files saved!")
