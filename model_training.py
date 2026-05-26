import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

print("Loading cleaned dataset...")
df = pd.read_csv('cleaned_real_estate_data.csv')
print(f"Dataset shape: {df.shape}")

# Identify categorical and numerical columns
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
# Also, if features like 'Resale' are numeric but categorical, they might need different handling, but let's stick to object types for LabelEncoding.
categorical_cols = [c for c in ['City', 'Location', 'Balcony'] if c in df.columns]

# Target variable is Price
target = 'Price'
features = [c for c in df.columns if c != target]

X = df[features]
y = df[target]

print("\nEncoding categorical features...")
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    # Fill any NaNs just in case before encoding
    X.loc[:, col] = X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown')
    X.loc[:, col] = X[col].astype(str)
    X.loc[:, col] = le.fit_transform(X[col]).astype(int)
    encoders[col] = le
    print(f"Encoded {col}")

# Ensure all features are numeric
try:
    X = X.astype(float)
    print("Successfully converted all features to float.")
except Exception as e:
    print(f"Error converting to float: {e}")
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    X = X.astype(float)

# Check for Location encoder specifically because it can have new unseen values in production
# we'll save it.
joblib.dump(encoders, 'categorical_encoders.pkl')
print("Saved LabelEncoders to categorical_encoders.pkl")

# We should also scale numerical features for Linear Regression to perform well, 
# although Tree based models don't strictly need it.
numerical_cols = [c for c in features if c not in categorical_cols]
scaler = StandardScaler()
if numerical_cols:
    print(f"Scaling numerical features: {numerical_cols}")
    X.loc[:, numerical_cols] = scaler.fit_transform(X[numerical_cols])
    joblib.dump(scaler, 'numerical_scaler.pkl')
    print("Saved StandardScaler to numerical_scaler.pkl")

# Splitting and Target Transformation
print("\nSplitting dataset into 80% train and 20% test...")
# Log-transform target before training
y_log = np.log1p(y)
X_train, X_test, y_train_log, y_test_log = train_test_split(X, y_log, test_size=0.2, random_state=42)

# Keep the original test prices for metric comparisons
y_test_original = np.expm1(y_test_log)

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100, max_depth=15), 
    'XGBoost': XGBRegressor(
        random_state=42, 
        n_estimators=300, 
        learning_rate=0.05, 
        max_depth=8, 
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8
    )
}

results = {}
best_model = None
best_r2_score = -float('inf')
best_model_name = ""

print("\nTraining and evaluating models...")
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train_log)
    y_pred_log = model.predict(X_test)
    
    # Inverse transform predictions back to original scale (rupees) before scoring
    y_pred_original = np.expm1(y_pred_log)
    
    # Calculate metrics on original scale
    rmse = root_mean_squared_error(y_test_original, y_pred_original)
    mai = mean_absolute_error(y_test_original, y_pred_original)
    
    # We must calculate R2 on the original scale to see if the real-world predictions are actually better
    r2 = r2_score(y_test_original, y_pred_original)
    
    results[name] = {'RMSE': rmse, 'MAE': mai, 'R2': r2}
    
    print(f"  RMSE: {rmse:,.2f}")
    print(f"  MAE:  {mai:,.2f}")
    print(f"  R2:   {r2:.4f}")
    
    if r2 > best_r2_score:
        best_r2_score = r2
        best_model = model
        best_model_name = name

print("\n--------------------------------------------------")
print("Model Comparison Summary:")
for name, metrics in results.items():
    print(f"{name:18} | RMSE: {metrics['RMSE']:>12,.2f} | MAE: {metrics['MAE']:>10,.2f} | R2: {metrics['R2']:>7.4f}")
print("--------------------------------------------------")

print(f"\nBest Model: {best_model_name} (R2: {best_r2_score:.4f})")
joblib.dump(best_model, 'best_model.pkl')
joblib.dump(list(X.columns), 'feature_names.pkl') # Save feature order for the web app
print(f"Saved best model to 'best_model.pkl' and feature names to 'feature_names.pkl'")

print("\nPhase 2 Complete.")

