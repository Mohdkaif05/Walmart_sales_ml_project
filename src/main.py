import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

df=pd.read_csv(r"D:\forcasting_ml_project\data\feature_engg.csv")  

df['Date'] = pd.to_datetime(df['Date'])
df['Type'] = df['Type'].astype('category').cat.codes

df = df.drop(columns=["Date"], errors='ignore')


X = df.drop("Weekly_Sales", axis=1)
y = df["Weekly_Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

rf = RandomForestRegressor(
    n_estimators=120,
    max_depth=12,
    n_jobs=-1,
    random_state=42
)

rf.fit(X_train, y_train)

with open("random_forest_model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("Model trained and saved as random_forest_model.pkl")
