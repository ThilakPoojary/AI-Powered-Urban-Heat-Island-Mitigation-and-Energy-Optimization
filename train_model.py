# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# ------------- Load CSV (adjust path if needed) -------------
CSV_PATH = "Bengaluru_UHI_Dataset_with_LatLon.csv"
df = pd.read_csv(CSV_PATH)

# ------------- Keep required columns; drop any rows with NaN -------------
# Expected columns: Latitude, Longitude, LST, NDVI, Building_Density, Nightlights, Weather_Temp
required_cols = ["Latitude","Longitude","LST","NDVI","Building_Density","Nightlights","Weather_Temp"]
df = df[required_cols].dropna().reset_index(drop=True)

# ------------- Features and target -------------
X = df[["NDVI","Building_Density","Nightlights","Weather_Temp"]].values
y = df["LST"].values   # LST in Kelvin (or K). We'll convert to °C when displaying

# ------------- Train/test split -------------
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index.values, test_size=0.2, random_state=42
)

# ------------- Train RandomForest -------------
model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
print("Training RandomForest...")
model.fit(X_train, y_train)

# ------------- Evaluate -------------
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"Test RMSE: {rmse:.4f} (K); R2: {r2:.4f}")

# ------------- Feature importance (ordered) -------------
feat_names = ["NDVI","Building_Density","Nightlights","Weather_Temp"]
importances = model.feature_importances_
fi = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)
print("Feature importances:")
for name, imp in fi:
    print(f"  {name}: {imp:.4f}")

# ------------- Build nearest-neighbor index (for quick lookup by lat/lon) -------------
coords = df[["Latitude","Longitude"]].values
nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree").fit(coords)

# ------------- Save model and assets -------------
joblib.dump(model, "model.joblib")
joblib.dump(nn, "nn_index.joblib")
# We save a small sample of the DataFrame used so the app can look-up features
# Keep only needed columns to reduce size
df_sample = df[["Latitude","Longitude","NDVI","Building_Density","Nightlights","Weather_Temp","LST"]]
joblib.dump(df_sample, "df_sample.pkl")

print("Saved: model.joblib, nn_index.joblib, df_sample.pkl")
print("Training complete.")
